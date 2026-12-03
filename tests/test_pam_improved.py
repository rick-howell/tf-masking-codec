"""Tests for the improved PAM (codec/psychoacoustic_improved.py)."""
import numpy as np

from codec.decoder import decode_bytes
from codec.encoder import PAMS, encode_array
from codec.mdct import mdct
from codec.psychoacoustic import analyze as baseline
from codec.psychoacoustic_improved import analyze

FS = 48000


def db_change(x):
    X = mdct(x)
    return 10 * np.log10(analyze(x, X).allowed_noise / baseline(x, X).allowed_noise)


def test_steady_tone_gives_the_baseline():
    """A steady masker: the surface is flat in time and the model reduces
    to the baseline (away from the start and end of the signal)."""
    x = 0.3 * np.sin(2 * np.pi * 1000 * np.arange(2 * FS) / FS)
    assert np.max(np.abs(db_change(x)[5:-5])) < 0.01


def test_steady_noise_stays_close_to_the_baseline():
    """Stationary noise: only its own random fluctuations show in time."""
    x = 0.05 * np.random.default_rng(0).standard_normal(2 * FS)
    d = db_change(x)[5:-5]
    assert -2.0 < d.mean() < 0.5 and d.min() > -8.0 and d.max() < 3.0


def test_onset_after_silence_lowers_the_allowance_before_it():
    """Noise starting late in a frame's window: the baseline spreads the
    burst's masking over the whole window, the surface does not."""
    x = np.zeros(FS)
    start = 20 * 1024 + 512        # padded 20*1024 + 1536: frame 20's last quarter
    x[start:] = 0.1 * np.random.default_rng(1).standard_normal(FS - start)
    d = db_change(x)
    mid = slice(13, 36)            # bands from 1.5 to 12 kHz (above: threshold in quiet)
    assert np.all(d[19] == 0.0)                     # silence before: nothing changes
    assert np.median(d[20, mid]) < -10.0            # onset in the last quarter
    assert np.median(d[21, mid]) < -10.0            # onset in the first quarter
    assert np.max(np.abs(np.median(d[30:40], axis=1))) < 2.0   # inside the burst


def test_result_fields():
    x = 0.05 * np.random.default_rng(2).standard_normal(FS)
    X = mdct(x)
    r = analyze(x, X)
    assert r.allowed_noise.shape == (X.shape[0], 49) == r.band_feature.shape
    assert np.all(r.allowed_noise > 0)
    assert r.surface_db.shape == (4 * (X.shape[0] + 1), 1025)
    assert np.all((r.band_feature >= 0) & (r.band_feature <= 1))


def test_registered_and_round_trips():
    x = 0.05 * np.random.default_rng(3).standard_normal(FS)
    assert "improved" in PAMS
    data, st, _, _ = encode_array(x, 64_000, "improved")
    y, hdr = decode_bytes(data)
    assert hdr.pam_name == "improved" and len(y) == len(x)
    assert st.actual_bps <= 64_000
