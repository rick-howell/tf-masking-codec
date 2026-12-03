"""Tests for the evaluation metrics and viewer data (synthetic signals)."""

import json

import numpy as np
from scipy.io import wavfile

from codec.bands import SFB_OFFSETS_48K
from codec.bitstream import N_ACTIVE_BITS, band_bits, frame_layout
from codec.decoder import decode_bytes, decode_frames, to_pcm16
from codec.encoder import encode_array
from codec.quantize import dequantize
from evaluate import viewer_data
from evaluation.metrics import (ENV_BLOCK, condition, detect_onsets,
                                pre_echo, reference, summarize)

FS = 48_000


def test_band_bits_sum_to_frame_size():
    rng = np.random.default_rng(0)
    for i in range(20):
        q = np.rint(rng.laplace(0, 10 ** rng.uniform(-1, 2), 1024)).astype(np.int64)
        q[rng.random(1024) < i / 20] = 0
        sf = rng.integers(-100, 156, len(SFB_OFFSETS_48K) - 1)
        lay = frame_layout(q, sf)
        assert band_bits(q, sf, lay).sum() + N_ACTIVE_BITS == lay.bits


def test_decode_frames_matches_decode_bytes():
    x = 0.1 * np.random.default_rng(1).standard_normal(20_000)
    data, *_ = encode_array(x, 64_000)
    hdr, q, sf, coded = decode_frames(data)
    y, _ = decode_bytes(data)
    from codec.mdct import imdct
    assert np.array_equal(imdct(dequantize(q, sf), hdr.length), y)


def _burst_signal():
    rng = np.random.default_rng(2)
    x = np.zeros(FS)
    x[24_000:30_000] = 0.3 * rng.standard_normal(6000)     # onset at 0.5 s
    return x


def test_onset_detection_finds_the_burst():
    on = detect_onsets(_burst_signal()) * ENV_BLOCK / FS
    assert len(on) == 1 and abs(on[0] - 0.5) < 0.005


def test_pre_echo_sees_noise_before_onset_only():
    x = _burst_signal()
    ref = reference("synthetic", x + 1e-4 * np.random.default_rng(3).standard_normal(FS))
    before, after = np.zeros(FS), np.zeros(FS)
    before[23_000:23_900] = 0.01          # inside 40..5 ms before the onset
    after[30_500:31_400] = 0.01
    pb = pre_echo(ref, before, ref.x)
    pa = pre_echo(ref, after, ref.x)
    assert pb[0] > 20 and pa[0] < pb[0] - 50       # after-onset error ignored


def test_condition_and_viewer_data(tmp_path):
    x = _burst_signal() + 0.01 * np.sin(2 * np.pi * 440 * np.arange(FS) / FS)
    ref = reference("synthetic", x)
    conds = []
    for pam in ("baseline", "improved"):
        data, st, _, _ = encode_array(x, 64_000, pam)
        pac, wav = tmp_path / f"{pam}.pac", tmp_path / f"{pam}.wav"
        pac.write_bytes(data)
        y, hdr = decode_bytes(data)
        wavfile.write(wav, FS, to_pcm16(y)[0])
        c = condition(ref, pac, wav, pam, 64)
        assert c.frame_bits.sum() == st.side_bits + st.coef_bits
        assert abs(c.actual_kbps - st.actual_bps / 1000) < 1e-9
        row = summarize(ref, c)
        assert row["onsets"] == 1 and row["pre_echo_median_db"] is not None
        conds.append(c)
    d = viewer_data({"synthetic": ref}, conds)
    json.dumps(d)                                         # serializable
    assert set(d["excerpts"]["synthetic"]["conditions"]["64"]) == {"baseline", "improved"}
