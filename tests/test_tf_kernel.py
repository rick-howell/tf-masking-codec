"""Tests for the masking kernel and temporal gains (codec/tf_kernel.py)."""
import numpy as np
import pytest

from codec.tf_kernel import (box_distance, erb_ratio, kernel_db, log_time,
                             temporal_gains)


def test_kernel_peak_is_zero_and_far_slopes_match():
    assert abs(kernel_db(0.0, 25.0, 10.0, 1.0)) < 1e-12
    x = np.linspace(-50, 50, 2001)
    assert np.all(kernel_db(x, 25.0, 10.0, 1.0) <= 1e-12)
    far = 1e5
    assert kernel_db(-far - 1, 25.0, 10.0, 1.0) - kernel_db(-far, 25.0, 10.0, 1.0) == pytest.approx(-25.0, abs=1e-6)
    assert kernel_db(far + 1, 25.0, 10.0, 1.0) - kernel_db(far, 25.0, 10.0, 1.0) == pytest.approx(-10.0, abs=1e-6)


def test_kernel_reproduces_schroeder_spreading():
    dz = np.linspace(-6, 6, 1201)
    schroeder = 15.81 + 7.5 * (dz + 0.474) - 17.5 * np.sqrt(1 + (dz + 0.474) ** 2)
    assert np.max(np.abs(kernel_db(dz, 25.0, 10.0, 1.0) - schroeder)) < 0.02


def test_kernel_rejects_bad_slopes():
    with pytest.raises(ValueError):
        kernel_db(0.0, -1.0, 10.0, 1.0)


def test_box_distance_tone_limit_and_plateau():
    x = np.linspace(-5, 5, 101)
    assert np.allclose(box_distance(x, 1.0, 1.0, 8.0), x - 1.0, atol=1e-12)
    assert abs(box_distance(5.0, 0.0, 10.0, 8.0)) < 1e-6        # inside: ~0


def test_log_time_is_linear_then_logarithmic():
    assert log_time(0.1, 10.0) == pytest.approx(0.1, rel=0.01)
    assert log_time(200.0, 10.0) < 0.2 * 200.0


def test_temporal_gains_shape():
    lags = np.arange(-4, 12)
    g = temporal_gains(np.array([500.0, 1000.0, 8000.0]), lags, 256 / 48,
                       2.5, 2.0, 10.0, 2.0, 0.5, 1.0)
    assert np.allclose(g[:, lags == 0], 1.0, atol=1e-3)
    assert np.all(np.diff(g[:, lags >= 0], axis=1) < 0)       # forward decays
    assert np.all(np.diff(g[:, lags <= 0], axis=1) > 0)       # backward rises to the masker
    one = lags == 1
    assert np.all(g[:, lags == -1] < g[:, one])               # backward steeper than forward
    assert np.allclose(g[0], g[1])                            # floor: 500 Hz behaves as 1 kHz
    assert np.all(g[2, lags != 0] < g[1, lags != 0])          # wide filters recover faster
    assert erb_ratio(1000.0, 0.0) == pytest.approx(1.0)
