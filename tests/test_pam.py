"""Sanity tests for the baseline psychoacoustic model."""

import numpy as np

from codec import FS
from codec.mdct import M, mdct
from codec.psychoacoustic import (
    FULL_SCALE_SPL, analyze, block_power, fft_freqs, hz_to_bark,
    power_to_db_spl, spreading_db, threshold_in_quiet_db,
)

t = np.arange(4 * 2048) / FS


def test_bark_scale_landmarks():
    assert abs(hz_to_bark(1000) - 8.5) < 0.1
    assert 24.0 < hz_to_bark(24000) < 25.5


def test_threshold_in_quiet_shape():
    f = np.linspace(500, 8000, 2000)
    ath = threshold_in_quiet_db(f)
    fmin = f[np.argmin(ath)]
    assert 3000 < fmin < 4000 and -6 < ath.min() < -4   # ear-canal resonance dip
    assert threshold_in_quiet_db(50) > 30                 # low-frequency rise


def test_spreading_function_peak_and_slopes():
    assert abs(spreading_db(0.0)) < 0.05
    # asymptotic slopes, away from the rounded peak
    lower = spreading_db(-3.0) - spreading_db(-4.0)       # dB per Bark below
    upper = spreading_db(3.0) - spreading_db(4.0)         # dB lost per Bark above
    assert 23 < lower < 26 and 9 < upper < 11


def test_full_scale_sine_calibrates_to_96_db():
    x = np.sin(2 * np.pi * 997 * t)
    p = block_power(x[:2048])
    total_db = power_to_db_spl(p.sum())
    assert abs(total_db - FULL_SCALE_SPL) < 0.1


def test_silence_threshold_equals_quiet_threshold():
    res = analyze(np.zeros(10_000))
    assert np.allclose(res.global_db[2], res.ath_db, atol=1e-6)


def test_tone_masking_curve_is_asymmetric_and_below_tone():
    x = 10 ** (-16 / 20) * np.sin(2 * np.pi * 1000 * t)  # ~80 dB SPL
    res = analyze(x)
    g, s = res.global_db[2], res.spectrum_db[2]
    k = int(np.argmax(s))
    assert 3 < s[k] - g[k] < 20                           # threshold just under tone
    # compare signal-dependent masking only (quiet threshold dominates at 400 Hz)
    m, f = res.masked_db[2], fft_freqs()
    up = m[np.argmin(abs(f - 2000))]                      # ~ +4.6 Bark
    down = m[np.argmin(abs(f - 400))]                     # ~ -4.6 Bark
    assert up > down + 40                                 # upward spread of masking


def test_white_noise_mdct_calibration():
    rng = np.random.default_rng(1)
    sigma = 0.01
    x = sigma * rng.standard_normal(48000)
    p = block_power(x[:2048 * 20].reshape(20, 2048)).mean(axis=0)
    X = mdct(x)
    # per-line MDCT energy should equal M * per-bin FFT power
    ratio = np.mean(X[1:-1] ** 2) / (M * p[1:-1].mean())
    assert 0.9 < ratio < 1.1


def test_loud_tone_band_has_positive_smr():
    x = 10 ** (-16 / 20) * np.sin(2 * np.pi * 1000 * t)
    res = analyze(x)
    assert res.smr_db[2].max() > 10
    assert res.allowed_noise.shape == (res.smr_db.shape[0], 49)
