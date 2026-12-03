"""Tests for the sub-block time-frequency masking steps (codec/tf_masking.py)."""
import numpy as np

from codec import tf_masking as tf


def test_owner_frames_are_the_middle_four_subblocks():
    k = 10
    owner = tf.owner_frames(4 * (k + 1), k)
    for f in range(1, k - 1):
        assert np.all(owner[4 * f + 2:4 * f + 6] == f)
    assert owner[0] == 0 and owner[-1] == k - 1


def test_subblock_weights_peak_at_centre():
    w = tf.subblock_weights(np.sin(np.pi * (np.arange(2048) + 0.5) / 2048))
    assert w.max() == 1.0 and w[3] == w[4] == 1.0 and w[0] < 0.1


def test_envelope_bands_are_wide_enough():
    bark = np.linspace(0, 25, 129)
    band = tf.envelope_bands(bark, 4, 1.0)
    assert band[0] == 0 and np.all(np.diff(band) >= 0)
    sizes = np.bincount(band)
    assert np.all(sizes >= 4)


def test_envelope_of_steady_power_is_one():
    k = 6
    power = np.full((4 * (k + 1), 3), 2.0)
    eta = tf.envelope(power, k, tf.subblock_weights(np.hanning(2048)))
    assert np.allclose(eta, 1.0)


def test_soft_maximum_keeps_a_steady_masker_unchanged():
    lags = np.arange(-2, 5)
    gains = np.array([[0.1, 0.5, 1.0, 0.7, 0.4, 0.2, 0.1]] * 3)
    m = np.full((40, 3), 3.0)
    t = tf.spread_in_time(m, gains, lags, 8.0)
    assert np.allclose(t[5:-5], 3.0)


def test_soft_maximum_onset_masks_backwards_only_by_the_gain():
    lags = np.arange(-2, 5)
    gains = np.array([[0.01, 0.1, 1.0, 0.7, 0.4, 0.2, 0.1]])
    m = np.zeros((20, 1))
    m[10:] = 1.0                                         # onset at block 10
    t = tf.spread_in_time(m, gains, lags, 8.0)[:, 0]
    assert t[8] < t[9] < t[10]                           # rises towards the onset
    assert t[9] < 0.15 and t[7] < 1e-6                   # nothing before the backward reach


def test_frame_threshold_is_min_over_window_weighted():
    k = 3
    surface = np.ones((4 * (k + 1), 2))
    surface[5, 0] = 0.01                                 # a dip in frame 1's window
    w = tf.subblock_weights(np.sin(np.pi * (np.arange(2048) + 0.5) / 2048))
    thr = tf.frame_threshold(surface, k, w)
    assert np.isclose(thr[1, 0], 0.01 / w[1]) and np.isclose(thr[1, 1], 1.0)
