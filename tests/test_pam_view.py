"""Tests for the PAM viewer data (evaluation/pam_view.py)."""
import base64
import json
from pathlib import Path

import numpy as np

from codec.encoder import encode_array
from codec.mdct import mdct
from codec.psychoacoustic import fft_freqs
from evaluation.pam_view import (N_FREQ, b64_i8, b64_i16, display_grid, excerpt_data,
                                 lowered_db, on_grid, page_data)

ROOT = Path(__file__).resolve().parents[1]
FS = 48000


def test_encodings_round_trip():
    v = np.array([-12.34, 0.0, 99.9])
    raw = np.frombuffer(base64.b64decode(b64_i16(v)), "<i2") / 10
    assert np.allclose(raw, v, atol=0.05)
    raw8 = np.frombuffer(base64.b64decode(b64_i8([-40, 3.4, 200])), "i1")
    assert raw8.tolist() == [-40, 3, 127]


def test_display_grid_interpolates_per_bin_values():
    db = np.log10(fft_freqs() + 1.0)[None, :] * 10
    out = on_grid(db, display_grid())
    assert out.shape == (1, N_FREQ)
    assert np.allclose(out[0], np.interp(display_grid(), fft_freqs(), db[0]))


def test_lowered_counts_only_stricter_bands():
    base = np.ones((2, 49))
    impr = base.copy()
    impr[0, :7] = 0.1                       # 10 dB stricter in 7 bands
    impr[1, :] = 10.0                       # more lenient everywhere
    mean, top = lowered_db(base, impr)
    assert np.allclose(mean, [10 * 7 / 49, 0]) and np.allclose(top, [10, 0])


def test_excerpt_data_has_everything_the_page_reads(tmp_path):
    rng = np.random.default_rng(4)
    x = np.zeros(FS // 2)
    x[12000:] = 0.1 * rng.standard_normal(len(x) - 12000)
    X = mdct(x)
    files = {64: {}}
    for pam in ("baseline", "improved"):
        data, st, _, _ = encode_array(x, 64_000, pam)
        pac = tmp_path / f"{pam}.pac"
        pac.write_bytes(data)
        files[64][pam] = (pac, f"decoded/{pam}.wav", st.actual_bps / 1000)
    d = excerpt_data("synthetic", x, X, files)
    K = X.shape[0]
    assert d["K"] == K and d["S"] == 4 * (K + 1)
    assert len(base64.b64decode(d["spectrum"])) == 2 * K * N_FREQ
    assert len(base64.b64decode(d["surface"])) == d["S"] * N_FREQ
    assert len(d["bits"]["64"]["improved"]) == K and len(d["ath"]) == N_FREQ
    json.dumps(page_data({"synthetic": d}))


def test_template_has_its_placeholders():
    html = (ROOT / "evaluation" / "pam_view_template.html").read_text(encoding="utf-8")
    assert "/*__DATA__*/null" in html and "/*__FONTS__*/" in html
