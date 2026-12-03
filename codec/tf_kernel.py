"""Smooth masking kernel and the temporal masking gains built from it.

The asymmetric hyperbolic kernel K(x; a, b, w) is 0 at x = 0 (its maximum),
falls with slope a for x < 0 and slope b for x > 0, and rounds the corner
over about w. With a = 25, b = 10, w = 1 (x in Bark) it equals Schroeder's
spreading function used by the baseline PAM to within 0.01 dB, so the
baseline's frequency spreading is one slice of the same family. Here it is
used along the time axis (x in ms): steep backward (pre-) masking, shallow
forward (post-) masking.

All functions are pure and elementwise, so they are differentiable and port
to an autodiff library by swapping np.* for its functions.
"""

import numpy as np

ERB_1KHZ = 24.7 * (4.37 + 1.0)       # Glasberg & Moore ERB at 1 kHz, Hz


def softplus(x, sharpness: float):
    """ln(1 + exp(sharpness * x)) / sharpness, computed without overflow."""
    return np.logaddexp(0.0, sharpness * np.asarray(x, dtype=np.float64)) / sharpness


def box_distance(x, lo: float, hi: float, sharpness: float):
    """Smooth signed distance of x outside the interval [lo, hi].

    About 0 inside, about x - hi above it, about x - lo below it; exactly
    x - lo when lo == hi.
    """
    return softplus(x - hi, sharpness) - softplus(lo - x, sharpness)


def log_time(x, tau_ms: float):
    """tau * ln(1 + x / tau) for x >= 0: about x for x << tau, then
    logarithmic. Forward masking decays roughly linearly in log time; this
    warp gives the linear kernel slope that shape."""
    return tau_ms * np.log1p(np.asarray(x, dtype=np.float64) / tau_ms)


def kernel_db(x, a, b, w):
    """Asymmetric hyperbolic kernel K(x; a, b, w) in dB (<= 0, K(0) = 0).

    a: slope magnitude for x < 0, b: for x > 0 (both > 0), w: corner radius.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.any(a <= 0) or np.any(b <= 0) or w <= 0:
        raise ValueError("kernel slopes and corner radius must be positive")
    s = np.sqrt(a * b)
    v = np.asarray(x, dtype=np.float64) / w + (a - b) / (2.0 * s)
    return w * (s + 0.5 * (a - b) * v - 0.5 * (a + b) * np.sqrt(1.0 + v * v))


def kernel_partials(x, a, b, w):
    """Exact partial derivatives of kernel_db: (dK/dx, dK/da, dK/db, dK/dw).

    With s = sqrt(ab), delta = (a - b) / 2s, v = x/w + delta, R = sqrt(1 + v^2)
    and g = (a - b)/2 - (a + b)/2 * v/R:
        dK/dx = g
        dK/da = w (b/2s + v/2 - R/2) + w g d(delta)/da
        dK/db = w (a/2s - v/2 - R/2) + w g d(delta)/db
        dK/dw = K/w - g x/w
    """
    x = np.asarray(x, dtype=np.float64)
    s = np.sqrt(a * b)
    v = x / w + (a - b) / (2.0 * s)
    r = np.sqrt(1.0 + v * v)
    g = 0.5 * (a - b) - 0.5 * (a + b) * v / r
    d_delta_da = 1.0 / (2 * s) - (a - b) * b / (4 * s ** 3)
    d_delta_db = -1.0 / (2 * s) - (a - b) * a / (4 * s ** 3)
    dk_da = w * (b / (2 * s) + 0.5 * v - 0.5 * r) + w * g * d_delta_da
    dk_db = w * (a / (2 * s) - 0.5 * v - 0.5 * r) + w * g * d_delta_db
    dk_dw = kernel_db(x, a, b, w) / w - g * x / w
    return g, dk_da, dk_db, dk_dw


def erb_ratio(f_hz, floor: float):
    """ERB(f) / ERB(1 kHz), clamped from below at `floor`.

    Wide (high-frequency) auditory filters respond and recover faster, so
    temporal slopes are scaled by this ratio.
    """
    erb = 24.7 * (4.37 * np.asarray(f_hz, dtype=np.float64) / 1000.0 + 1.0)
    return np.maximum(erb / ERB_1KHZ, floor)


def temporal_gains(f_hz, lags, block_ms: float, pre_db_per_ms: float,
                   post_db_per_ms: float, post_tau_ms: float, corner_ms: float,
                   sharpness: float, rho_floor: float) -> np.ndarray:
    """Linear power gains G[i, n] of a one-block masker at lag n blocks.

    A masker occupies the block [0, block_ms]; the gain is evaluated at the
    centre of the block n blocks later (n > 0: forward masking, n < 0:
    backward masking). G[:, n == 0] is 1 (to 1e-4: the log-time warp
    makes the box slightly asymmetric). Time after the masker is
    warped by log_time(., post_tau_ms). Slopes are given at 1 kHz and scaled
    per frequency by erb_ratio().

    f_hz: (F,) maskee frequencies.  lags: (L,) integer lags.  Returns (F, L).
    """
    t = (np.asarray(lags, dtype=np.float64) + 0.5) * block_ms
    after = log_time(softplus(t - block_ms, sharpness), post_tau_ms)
    d = after - softplus(0.0 - t, sharpness)                       # (L,)
    rho = erb_ratio(f_hz, rho_floor)[:, None]                      # (F, 1)
    k = kernel_db(d[None, :], pre_db_per_ms * rho, post_db_per_ms * rho,
                  corner_ms)
    return 10.0 ** (k / 10.0)


def masker_surface_db(z_bark, t_ms, f_hz, band: tuple, duration_ms: float,
                      freq_slopes: tuple, pre_db_per_ms: float,
                      post_db_per_ms: float, post_tau_ms: float, corner_ms: float,
                      sharpness_t: float, rho_floor: float,
                      sharpness_z: float = 8.0) -> np.ndarray:
    """Threshold of one masker over (frequency, time), dB re its plateau.

    The masker fills band = (z_lo, z_hi) Bark and [0, duration_ms]. Frequency
    skirts: kernel_db(box distance in Bark, *freq_slopes) with freq_slopes =
    (a, b, w). Time skirts: as temporal_gains(), slopes scaled by the ERB
    ratio of each evaluation channel (f_hz, same shape as z_bark).
    z_bark, f_hz: (F,), t_ms: (T,). Returns (F, T); 0 dB on the plateau.
    """
    k_z = kernel_db(box_distance(z_bark, band[0], band[1], sharpness_z), *freq_slopes)
    after = log_time(softplus(np.asarray(t_ms) - duration_ms, sharpness_t), post_tau_ms)
    d_t = after - softplus(0.0 - np.asarray(t_ms), sharpness_t)
    rho = erb_ratio(f_hz, rho_floor)[:, None]
    k_t = kernel_db(d_t[None, :], pre_db_per_ms * rho, post_db_per_ms * rho, corner_ms)
    return k_z[:, None] + k_t
