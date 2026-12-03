"""MDCT / IMDCT with sine window, framing, padding and overlap-add.

Conventions
-----------
* Window length N = 2M = 2048, hop M = 1024, M coefficients per frame.
* Sine window w[n] = sin(pi (n + 0.5) / N). It satisfies the Princen-Bradley
  condition w[n]^2 + w[n+M]^2 = 1, so time-domain aliasing cancels in
  overlap-add (TDAC).
* Orthonormal scaling: forward and inverse both use sqrt(2/M), so the lapped
  transform is orthogonal (total coefficient energy == signal energy).

Boundary handling
-----------------
For a signal of L samples we prepend M zeros and append zeros up to a total of
(K + 1) * M samples, where K = ceil(L / M) + 1 is the number of frames. Every
original sample is then covered by exactly two half-overlapping frames, so
aliasing cancels everywhere, including the first and last samples. The
decoder needs only L (stored in the bitstream header) to trim the output.
"""

from functools import lru_cache

import numpy as np

from . import HOP

M = HOP
N = 2 * M


@lru_cache(maxsize=None)
def sine_window(n: int = N) -> np.ndarray:
    return np.sin(np.pi * (np.arange(n) + 0.5) / n)


@lru_cache(maxsize=None)
def _basis(m: int = M) -> np.ndarray:
    """(m, 2m) MDCT basis matrix, including orthonormal scale sqrt(2/m)."""
    n = np.arange(2 * m)
    k = np.arange(m)
    n0 = 0.5 + m / 2.0
    return np.sqrt(2.0 / m) * np.cos(np.pi / m * np.outer(k + 0.5, n + n0))


def num_frames(length: int) -> int:
    """Number of MDCT frames K used for a signal of `length` samples."""
    return int(np.ceil(length / M)) + 1


def pad_signal(x: np.ndarray) -> np.ndarray:
    """Zero-pad so every sample lies in two overlapping frames."""
    x = np.asarray(x, dtype=np.float64)
    k = num_frames(len(x))
    out = np.zeros((k + 1) * M)
    out[M:M + len(x)] = x
    return out


def mdct_frame(block: np.ndarray) -> np.ndarray:
    """MDCT of one 2M-sample block (window applied here)."""
    return _basis() @ (sine_window() * block)


def imdct_frame(coeffs: np.ndarray) -> np.ndarray:
    """Windowed IMDCT of one frame -> 2M samples ready for overlap-add."""
    return sine_window() * (_basis().T @ coeffs)


def mdct(x: np.ndarray) -> np.ndarray:
    """Analyse a whole signal. Returns coefficients of shape (K, M)."""
    xp = pad_signal(x)
    k = num_frames(len(x))
    idx = np.arange(k)[:, None] * M + np.arange(N)[None, :]   # (K, 2M) blocks
    blocks = xp[idx] * sine_window()[None, :]
    return blocks @ _basis().T


def imdct(coeffs: np.ndarray, length: int) -> np.ndarray:
    """Synthesise from (K, M) coefficients and trim to `length` samples."""
    coeffs = np.atleast_2d(coeffs)
    k = coeffs.shape[0]
    frames = (coeffs @ _basis()) * sine_window()[None, :]    # (K, 2M)
    out = np.zeros((k + 1) * M)
    for i in range(k):
        out[i * M:i * M + N] += frames[i]
    return out[M:M + length]
