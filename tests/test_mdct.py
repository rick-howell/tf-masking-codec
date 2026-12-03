"""Reconstruction tests for the MDCT filterbank (no quantization)."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from codec.mdct import M, N, imdct, mdct, num_frames, sine_window

TOL = 1e-10
ROOT = Path(__file__).resolve().parents[1]


def test_princen_bradley():
    w = sine_window()
    assert np.allclose(w[:M] ** 2 + w[M:] ** 2, 1.0, atol=1e-14)
    assert len(w) == N == 2048 and M == 1024


@pytest.mark.parametrize("length", [1, 2, 7, 1023, 1024, 1025, 2047, 2048,
                                    2049, 3000, 48000, 480000, 123457])
def test_perfect_reconstruction_arbitrary_lengths(length):
    rng = np.random.default_rng(length)
    x = rng.standard_normal(length)
    X = mdct(x)
    assert X.shape == (num_frames(length), M)
    y = imdct(X, length)
    assert y.shape == x.shape
    assert np.max(np.abs(y - x)) < TOL


def test_boundaries_impulses():
    """Impulses on the very first and last samples survive exactly."""
    length = 5000
    x = np.zeros(length)
    x[0] = 1.0
    x[-1] = -1.0
    y = imdct(mdct(x), length)
    assert np.max(np.abs(y - x)) < TOL


def test_dc_and_full_scale_sine():
    t = np.arange(48000) / 48000
    for x in (np.ones(48000), np.sin(2 * np.pi * 997 * t)):
        assert np.max(np.abs(imdct(mdct(x), len(x)) - x)) < TOL


def test_energy_conservation():
    """Orthogonal lapped transform: total coefficient energy == signal energy."""
    x = np.random.default_rng(0).standard_normal(10_000)
    X = mdct(x)
    assert np.isclose(np.sum(X ** 2), np.sum(x ** 2), rtol=1e-10)


@pytest.mark.parametrize("name", ["speech", "harpsichord", "castanets"])
def test_prepared_inputs(name):
    path = ROOT / "prepared" / f"{name}_48k_mono.wav"
    if not path.exists():
        pytest.skip("run prepare_inputs.py first")
    fs, data = wavfile.read(path)
    assert fs == 48000 and data.ndim == 1 and len(data) == 480000
    x = data.astype(np.float64) / 32768.0
    y = imdct(mdct(x), len(x))
    assert np.max(np.abs(y - x)) < TOL
    # bit-exact after re-quantizing to 16-bit PCM
    assert np.array_equal(np.round(y * 32768.0).astype(np.int16), data)
