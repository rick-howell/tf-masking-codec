"""End-to-end tests: encoder -> .pac file -> decoder in a fresh process."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from codec.container import HEADER_BYTES, Header
from codec.decoder import decode_bytes, to_pcm16
from codec.encoder import encode_array
from codec.mdct import imdct

ROOT = Path(__file__).resolve().parents[1]


def test_header_round_trip_and_magic():
    h = Header(fs=48000, length=480000, target_bps=96000, pam_id=0)
    b = h.pack()
    assert len(b) == HEADER_BYTES == 17
    assert Header.unpack(b) == h
    with pytest.raises(ValueError):
        Header.unpack(b"XXXX" + b[4:])


@pytest.mark.parametrize("length", [1000, 1024, 1025, 5000, 48001])
def test_arbitrary_lengths_decode_to_encoder_reconstruction(length):
    rng = np.random.default_rng(length)
    x = 0.1 * rng.standard_normal(length)
    data, st, _, X_hat = encode_array(x, 64_000)
    assert st.file_bits <= st.target_bits
    y, hdr = decode_bytes(data)
    assert hdr.length == length and len(y) == length
    assert np.array_equal(y, imdct(X_hat, length))


def test_too_short_for_header_is_rejected():
    with pytest.raises(ValueError):
        encode_array(np.zeros(10), 64_000)


def test_truncated_file_is_rejected():
    x = 0.1 * np.random.default_rng(0).standard_normal(5000)
    data, *_ = encode_array(x, 64_000)
    with pytest.raises(EOFError):
        decode_bytes(data[:-20])


def test_decoder_does_not_load_encoder_or_pam():
    code = ("import sys; import codec.decoder; "
            "print(any(m in sys.modules for m in "
            "('codec.encoder', 'codec.psychoacoustic')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("name", ["speech", "castanets"])
def test_cli_round_trip_in_fresh_process(tmp_path, name):
    src = ROOT / "prepared" / f"{name}_48k_mono.wav"
    if not src.exists():
        pytest.skip("run prepare_inputs.py first")
    pac, wav = tmp_path / "x.pac", tmp_path / "x.wav"
    for args in (["encode.py", str(src), str(pac), "--rate", "64"],
                 ["decode.py", str(pac), str(wav)]):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True,
                       capture_output=True)
    _, pcm_in = wavfile.read(src)
    fs, pcm_out = wavfile.read(wav)
    assert fs == 48000 and pcm_out.dtype == np.int16
    assert len(pcm_out) == len(pcm_in)                     # same length
    assert pac.stat().st_size * 8 <= 64_000 * len(pcm_in) / 48000
    # aligned: the decoded signal correlates best with the input at lag 0
    x, y = pcm_in / 32768.0, pcm_out / 32768.0
    c = [np.dot(x[2048 + d:-2048 + d], y[2048:-2048]) for d in range(-64, 65)]
    assert int(np.argmax(c)) - 64 == 0
    # and matches the in-process encoder's reconstruction bit for bit
    _, _, _, X_hat = encode_array(x, 64_000)
    assert np.array_equal(pcm_out, to_pcm16(imdct(X_hat, len(x)))[0])


def test_conversion_level_and_mixdown():
    from codec.audio import to_codec_input
    fs_in = 44100
    t = np.arange(fs_in) / fs_in
    left = 0.5 * np.sin(2 * np.pi * 1000 * t)
    stereo = np.stack([left, left], axis=1)
    stereo_i16 = np.round(stereo * 32768).astype(np.int16)
    y = to_codec_input(stereo_i16, fs_in)
    assert len(y) == 48000                                  # 1 s at 48 kHz
    mid = y[2000:-2000]                                     # skip filter edges
    assert abs(np.sqrt(2 * np.mean(mid ** 2)) - 0.5) < 1e-3  # level kept
    # opposite-polarity channels cancel in the mixdown
    assert np.max(np.abs(to_codec_input(np.stack([left, -left], 1), fs_in))) < 1e-12
    # 48 kHz mono passes through untouched
    x = np.random.default_rng(0).standard_normal(1000)
    assert np.array_equal(to_codec_input(x, 48000), x)


def test_cli_accepts_44k1_stereo(tmp_path):
    fs_in, n = 44100, 44100 // 2
    rng = np.random.default_rng(5)
    data = np.round(3000 * rng.standard_normal((n, 2))).astype(np.int16)
    src, pac, wav = tmp_path / "in.wav", tmp_path / "x.pac", tmp_path / "x.wav"
    wavfile.write(src, fs_in, data)
    for args in (["encode.py", str(src), str(pac), "--rate", "96"],
                 ["decode.py", str(pac), str(wav)]):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True,
                       capture_output=True)
    fs, out = wavfile.read(wav)
    assert fs == 48000 and out.ndim == 1
    assert len(out) == int(np.ceil(n * 48000 / 44100))     # 0.5 s at 48 kHz
