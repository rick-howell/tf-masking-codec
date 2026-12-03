"""Time-frequency masking on a grid of short sub-blocks.

The baseline PAM computes one masking curve per 43 ms MDCT window, as if
everything inside the window happened at once. This module splits the
signal into sub-blocks of SUB samples (4 per hop, 8 per window) and works
out a masking threshold for each one:

1. envelope()          where in time each frame's energy sits, per
                       envelope band (short FFT, sub-block resolution)
2. masker_spectra()    the frame's long-FFT spectrum re-weighted by that
                       envelope: one masker spectrum per sub-block
3. (caller)            spreading across frequency, exactly as the baseline
4. spread_in_time()    spreading across time with temporal gains G[i, n],
                       combined as a normalised soft maximum
5. frame_threshold()   one threshold per frame: the lowest the surface
                       allows anywhere the frame's noise is, weighted by
                       the synthesis window's power

Sub-block s covers padded samples [s*SUB, (s+1)*SUB). Frame k's window
covers sub-blocks 4k .. 4k+7. All functions are pure.
"""

import numpy as np

from .mdct import M, N

SUB = 256                          # sub-block length, samples (5.33 ms at 48 kHz)
PER_HOP = M // SUB                 # 4 sub-blocks per hop
PER_WIN = N // SUB                 # 8 sub-blocks per window
SHORT_BINS = SUB // 2 + 1          # 129 bins of a SUB-point FFT


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------
def window_subblocks(n_frames: int) -> np.ndarray:
    """(K, 8) indices of the sub-blocks each frame's window covers."""
    return PER_HOP * np.arange(n_frames)[:, None] + np.arange(PER_WIN)[None, :]


def owner_frames(n_sub: int, n_frames: int) -> np.ndarray:
    """(S,) frame whose window centre is nearest each sub-block's centre.

    Frame k's centre is at sub-block boundary 4k + 4, so frame k owns
    sub-blocks 4k+2 .. 4k+5 (the middle four of its window).
    """
    s = np.arange(n_sub)
    return np.clip(np.rint((s - (PER_HOP - 0.5)) / PER_HOP), 0, n_frames - 1).astype(int)


def subblock_weights(window: np.ndarray) -> np.ndarray:
    """(8,) mean power of a 2048-sample window inside each sub-block,
    normalised so the largest is 1."""
    w = np.mean(np.asarray(window, dtype=np.float64).reshape(PER_WIN, SUB) ** 2, axis=1)
    return w / w.max()


# --------------------------------------------------------------------------
# Temporal envelope of the masker
# --------------------------------------------------------------------------
def envelope_bands(short_bark: np.ndarray, min_bins: int, min_bark: float) -> np.ndarray:
    """(129,) envelope-band index of each short-FFT bin.

    Neighbouring bins are grouped until a band holds at least min_bins bins
    and spans at least min_bark Bark, so each band's short-time power is a
    stable estimate. A short remainder at the top joins the band below.
    """
    band = np.empty(len(short_bark), dtype=int)
    b, start = 0, 0
    for r in range(len(short_bark)):
        band[r] = b
        if r + 1 - start >= min_bins and short_bark[r] - short_bark[start] >= min_bark:
            b, start = b + 1, r + 1
    if start < len(short_bark) and b > 0:
        band[start:] = b - 1
    return band


def short_time_power(x_padded: np.ndarray, band_of_bin: np.ndarray) -> np.ndarray:
    """(S, E) power per sub-block and envelope band (Hann, SUB-point FFT)."""
    n_sub = len(x_padded) // SUB
    blocks = x_padded[:n_sub * SUB].reshape(n_sub, SUB)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(SUB) / SUB)
    p = np.abs(np.fft.rfft(blocks * hann, axis=1)) ** 2
    out = np.zeros((n_sub, band_of_bin.max() + 1))
    np.add.at(out.T, band_of_bin, p.T)
    return out


def envelope(power: np.ndarray, n_frames: int, analysis_weights: np.ndarray) -> np.ndarray:
    """(S, E) eta: each sub-block's power relative to its owner frame's
    window average, weighted like the long analysis window (so a steady
    signal gives eta = 1). Bands with no energy get eta = 1."""
    win = window_subblocks(n_frames)                                   # (K, 8)
    mean = np.einsum("kue,u->ke", power[win], analysis_weights) / analysis_weights.sum()
    ref = mean[owner_frames(len(power), n_frames)]                     # (S, E)
    return np.divide(power, ref, out=np.ones_like(power), where=ref > 0)


def masker_spectra(frame_power: np.ndarray, eta: np.ndarray,
                   band_of_long_bin: np.ndarray) -> np.ndarray:
    """(S, 1025) masker power per sub-block: owner frame's long-FFT power
    times the envelope of the envelope band each long bin falls in."""
    owner = owner_frames(eta.shape[0], frame_power.shape[0])
    return frame_power[owner] * eta[:, band_of_long_bin]


# --------------------------------------------------------------------------
# Spreading in time and the frame threshold
# --------------------------------------------------------------------------
def spread_in_time(masked: np.ndarray, gains: np.ndarray, lags: np.ndarray,
                   alpha: float) -> np.ndarray:
    """(S, F) masking after temporal spreading.

    T[s, i] = ( sum_n (G[i, n] m[s - n, i])^alpha / sum_n G[i, n]^alpha )^(1/alpha)

    alpha > 1 makes this a soft maximum over sub-blocks: a steady masker cut
    into blocks masks exactly as much as uncut (T = m), while an onset
    masks the blocks before it only as far as the backward slope allows.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    n_sub = masked.shape[0]
    scale = masked.max(axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    m = masked / scale                                    # <= 1: no overflow
    acc = np.zeros_like(m)
    for col, n in enumerate(lags):
        lo, hi = max(0, n), min(n_sub, n_sub + n)         # s with 0 <= s - n < S
        acc[lo:hi] += (gains[:, col] * m[lo - n:hi - n]) ** alpha
    norm = np.sum(gains ** alpha, axis=1)
    return scale * (acc / norm) ** (1.0 / alpha)


def frame_threshold(surface: np.ndarray, n_frames: int,
                    noise_weights: np.ndarray) -> np.ndarray:
    """(K, F) per-frame threshold: min over the window's sub-blocks of
    surface / noise weight. The frame's quantization noise follows the
    synthesis window's power, so it must stay under the surface wherever it
    is, and least strictly where there is little of it."""
    win = window_subblocks(n_frames)
    return np.min(surface[win] / noise_weights[None, :, None], axis=1)
