"""
pam_masking_net.py
==================
A C-infinity ("differentiable everywhere") masking surface M(z, t) that covers
frequency (critical-band / Bark axis) and time (masker onset, duration,
pre-/post-masking) in one expression, plus analytic gradients.

Axes
----
z : Bark          (evaluation channel)
t : milliseconds  (evaluation time)

Model (see build-up in the chat)
--------------------------------
  d_z(z) = sp(z - z_hi) - sp(z_lo - z)         softplus distance outside the band
  d_t(t) = sp(t - t1)   - sp(t0 - t)           softplus distance outside the burst
  K(x; a, b, w)                                 asymmetric hyperbolic kernel
                                                (slope -a on x<0, -b on x>0)
  M(z,t) = L + 10log10(D/(D+D0)) - O(ton, zc)
           + K(d_z; s_l, s_u(L,fc), w_z)
           + K(d_t; r_pre(z), r_post(z,D), w_t)

  T(z,t) = 10/alpha * log10( I_ath^alpha + sum_k 10^(alpha M_k/10) )

Only NumPy is required.  Every function is elementwise, so a PyTorch / JAX port
is a search-and-replace of np.* for torch.* (np.logaddexp -> torch.logaddexp).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Sequence
import numpy as np

LN10 = np.log(10.0)


# --------------------------------------------------------------------------- #
# Scales
# --------------------------------------------------------------------------- #
def bark_to_hz(z):
    """Traunmuller (1990). Valid for roughly 0.5 .. 24 Bark."""
    return 1960.0 * (z + 0.53) / (26.28 - z)


def dbark_to_dhz(z):
    """d f / d z for Traunmuller's mapping."""
    return 1960.0 * 26.81 / (26.28 - z) ** 2


def erb_hz(f):
    """Glasberg & Moore ERB (Hz) at centre frequency f (Hz)."""
    return 24.7 * (4.37 * f / 1000.0 + 1.0)


def erb_ratio(z):
    """ERB(f(z)) / ERB(1 kHz) and its derivative w.r.t. z."""
    f = bark_to_hz(z)
    r = erb_hz(f) / erb_hz(1000.0)
    dr = (24.7 * 4.37 / 1000.0) * dbark_to_dhz(z) / erb_hz(1000.0)
    return r, dr


def ath_db(f):
    """Terhardt absolute threshold of hearing, dB SPL, f in Hz; plus d/df."""
    k = np.asarray(f, dtype=float) / 1000.0
    g = np.exp(-0.6 * (k - 3.3) ** 2)
    ath = 3.64 * k ** -0.8 - 6.5 * g + 1e-3 * k ** 4
    d_k = -2.912 * k ** -1.8 + 7.8 * (k - 3.3) * g + 4e-3 * k ** 3
    return ath, d_k / 1000.0


# --------------------------------------------------------------------------- #
# Smooth primitives
# --------------------------------------------------------------------------- #
def softplus(x, k):
    return np.logaddexp(0.0, k * x) / k


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def kernel(x, a, b, w):
    """
    Asymmetric hyperbolic kernel.  K(0)=0 (its maximum), slope ->  a on the
    negative side and -b on the positive side, corner radius w.
    With a=25, b=10, w=1 this is exactly Schroeder's (1979) spreading function.

    Returns K, dK/dx, dK/da, dK/db.
    """
    s = np.sqrt(a * b)
    delta = (a - b) / (2.0 * s)
    v = x / w + delta
    R = np.sqrt(1.0 + v * v)
    K = w * (s + 0.5 * (a - b) * v - 0.5 * (a + b) * R)
    dKdx = 0.5 * (a - b) - 0.5 * (a + b) * v / R

    ds_da, ds_db = b / (2 * s), a / (2 * s)
    dd_da = 1.0 / (2 * s) - (a - b) * ds_da / (2 * s * s)
    dd_db = -1.0 / (2 * s) - (a - b) * ds_db / (2 * s * s)
    common = lambda dd: 0.5 * (a - b) * dd - 0.5 * (a + b) * (v / R) * dd
    dKda = w * (ds_da + 0.5 * v - 0.5 * R + common(dd_da))
    dKdb = w * (ds_db - 0.5 * v - 0.5 * R + common(dd_db))
    return K, dKdx, dKda, dKdb


def box_distance(x, lo, hi, kappa):
    """
    Smooth signed distance outside [lo, hi]:
      ~0 inside, ~(x-hi) above, ~(x-lo) below.
    For lo == hi it equals x - lo exactly.  Returns d and dd/dx.
    """
    d = softplus(x - hi, kappa) - softplus(lo - x, kappa)
    dd = sigmoid(kappa * (x - hi)) + sigmoid(kappa * (lo - x))
    return d, dd


# --------------------------------------------------------------------------- #
# Parameters and maskers
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    # frequency axis
    kappa_z: float = 8.0      # softplus sharpness (1/Bark)
    s_lower: float = 27.0     # dB/Bark, lower skirt (Terhardt)
    w_z: float = 1.0          # kernel corner radius (Bark)
    s_upper_min: float = 3.0  # floor for level-dependent upper slope (dB/Bark)
    # time axis
    kappa_t: float = 0.5      # softplus sharpness (1/ms)
    w_t: float = 2.0          # kernel corner radius (ms)
    r_pre0: float = 2.5       # dB/ms backward slope at 1 kHz
    r_min: float = 0.25       # dB/ms asymptotic forward slope at 1 kHz
    D_h: float = 50.0         # ms, duration at which forward slope doubles
    D0: float = 200.0         # ms, temporal-integration constant
    couple: bool = True       # ERB-scale the time slopes with channel
    # combination
    alpha: float = 0.6        # power-law exponent for masker addition


@dataclass
class Masker:
    zc: float          # centre (Bark)
    B: float           # bandwidth (Bark); 0 -> pure tone
    t0: float          # onset (ms)
    D: float           # duration (ms)
    L: float           # level (dB SPL)
    ton: float = 1.0   # tonality in [0, 1]: 1 = tone-like, 0 = noise-like


# --------------------------------------------------------------------------- #
# Single masker
# --------------------------------------------------------------------------- #
def time_slopes(z, D, p: Params):
    """Channel- and duration-dependent (pre, post) time slopes and d/dz."""
    if p.couple:
        r, dr = erb_ratio(z)
    else:
        r, dr = np.ones_like(z), np.zeros_like(z)
    pre = p.r_pre0 * r
    post = p.r_min * (1.0 + p.D_h / D) * r
    return pre, post, p.r_pre0 * dr, p.r_min * (1.0 + p.D_h / D) * dr


def upper_slope(m: Masker, p: Params):
    fc = bark_to_hz(m.zc)
    return max(24.0 + 230.0 / fc - 0.2 * m.L, p.s_upper_min)


def masker_level(m: Masker, p: Params):
    """Plateau level inside the masker's own box (dB)."""
    offset = m.ton * (14.5 + m.zc) + (1.0 - m.ton) * 5.5
    return m.L + 10.0 * np.log10(m.D / (m.D + p.D0)) - offset


def masked_threshold(z, t, m: Masker, p: Params = Params(), grad=False):
    """M(z,t) in dB.  With grad=True also returns (dM/dz, dM/dt) analytically."""
    z = np.asarray(z, float)
    t = np.asarray(t, float)
    z_lo, z_hi = m.zc - m.B / 2, m.zc + m.B / 2
    t1 = m.t0 + m.D

    dz, ddz = box_distance(z, z_lo, z_hi, p.kappa_z)
    dt, ddt = box_distance(t, m.t0, t1, p.kappa_t)

    Kz, Kz_x, _, _ = kernel(dz, p.s_lower, upper_slope(m, p), p.w_z)
    pre, post, dpre, dpost = time_slopes(z, m.D, p)
    Kt, Kt_x, Kt_a, Kt_b = kernel(dt, pre, post, p.w_t)

    M = masker_level(m, p) + Kz + Kt
    if not grad:
        return M
    dMdz = Kz_x * ddz + Kt_a * dpre + Kt_b * dpost
    dMdt = Kt_x * ddt
    return M, dMdz, dMdt


def net(z, t, m: Masker, p: Params = Params()):
    """Normalised 'net' N in (0, 1]: ~1 on the masker's footprint, smooth skirts."""
    return 10.0 ** ((masked_threshold(z, t, m, p) - masker_level(m, p)) / 10.0)


# --------------------------------------------------------------------------- #
# Many maskers + threshold in quiet
# --------------------------------------------------------------------------- #
def global_threshold(z, t, maskers: Sequence[Masker], p: Params = Params(),
                     grad=False):
    """
    T(z,t) = 10/alpha * log10( I_ath^alpha + sum_k 10^(alpha*M_k/10) ).
    Smooth in (z,t).  With grad=True also returns (dT/dz, dT/dt).
    """
    z = np.asarray(z, float)
    t = np.asarray(t, float)
    a = p.alpha
    ath, dath_df = ath_db(bark_to_hz(z))
    terms = [10.0 ** (a * ath / 10.0)]
    dz_terms = [dath_df * dbark_to_dhz(z)]        # d ATH_dB / dz
    dt_terms = [np.zeros_like(t + z)]
    for m in maskers:
        M, dMz, dMt = masked_threshold(z, t, m, p, grad=True)
        terms.append(10.0 ** (a * M / 10.0))
        dz_terms.append(dMz)
        dt_terms.append(dMt)
    P = sum(terms)
    T = (10.0 / a) * np.log10(P)
    if not grad:
        return T
    dTdz = sum(w / P * d for w, d in zip(terms, dz_terms))
    dTdt = sum(w / P * d for w, d in zip(terms, dt_terms))
    return T, dTdz, dTdt
