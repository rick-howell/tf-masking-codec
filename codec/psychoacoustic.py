"""Baseline psychoacoustic model (PAM).

Pipeline for each MDCT frame
----------------------------
1. Spectrum. Hann-windowed 2048-point FFT of the *same* 2048-sample block the
   MDCT analyses, so model and transform see identical audio.
2. Level calibration. Assumed playback: a full-scale sine (peak amplitude 1.0)
   plays at 96 dB SPL. Each bin's power is scaled so the bins of a sine sum to
   its mean-square power, then mapped to dB SPL.
3. Threshold in quiet (Terhardt 1979). Frequency-dependent hearing sensitivity.
   It already contains the outer- and middle-ear transfer: the dip near
   3.3 kHz is the ear-canal quarter-wave resonance, and the rise at low
   frequencies follows the middle-ear transfer function.
4. Masking spread (Schroeder et al. 1979). Every FFT bin acts as a masker.
   Its power is spread along the Bark (critical-band) scale with an
   asymmetric spreading function: about +25 dB/Bark below the masker and
   -10 dB/Bark above it, mirroring the basilar-membrane excitation pattern
   that extends further toward higher-frequency places.
5. Masker offset. How far the masked threshold sits below the spread masker
   energy. The baseline treats every masker as tonal (tone-masking-noise,
   MPEG-1 Model 1 index: 6.025 + 0.275 z dB). This is the conservative case:
   quantization noise is noise, and a tone masks noise least well.
6. Global masking curve. Power sum of all spread, offset maskers, divided by
   the number of FFT bins in a critical band at the maskee frequency (the
   spread energy is what a whole critical band may hold, so it is turned
   into a per-bin density), plus the threshold in quiet.
7. Band allowances. Per scale-factor band, the allowed quantization-noise
   energy is (band width) x (minimum of the global curve inside the band),
   converted from SPL into MDCT-coefficient units. Using the minimum keeps
   the allowance safe for the most sensitive line in the band.

Every model choice above is a named function or parameter so an improved PAM
can replace one stage and leave the rest of the codec unchanged.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import FS, HOP
from .bands import SFB_OFFSETS_48K
from .mdct import M, N, pad_signal, num_frames

FULL_SCALE_SPL = 96.0           # dB SPL of a full-scale sine (assumption)
N_BINS = N // 2 + 1             # 1025 one-sided FFT bins
BIN_HZ = FS / N                 # 23.4375 Hz; equal to the MDCT line spacing
EPS = 1e-20


# --------------------------------------------------------------------------
# Auditory scales and curves
# --------------------------------------------------------------------------
def hz_to_bark(f):
    """Zwicker & Terhardt (1980) critical-band rate."""
    f = np.asarray(f, dtype=np.float64)
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def threshold_in_quiet_db(f):
    """Terhardt (1979) absolute threshold of hearing, dB SPL.

    Frequencies below 20 Hz are clamped to 20 Hz (the formula diverges at 0).
    """
    k = np.maximum(np.asarray(f, dtype=np.float64), 20.0) / 1000.0
    return 3.64 * k ** -0.8 - 6.5 * np.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4


def spreading_db(dz):
    """Schroeder spreading function. dz = maskee Bark - masker Bark."""
    dz = np.asarray(dz, dtype=np.float64)
    return 15.81 + 7.5 * (dz + 0.474) - 17.5 * np.sqrt(1.0 + (dz + 0.474) ** 2)


def masker_offset_db(z_masker):
    """Baseline: every masker treated as tonal (tone masking noise)."""
    return 6.025 + 0.275 * np.asarray(z_masker, dtype=np.float64)


# --------------------------------------------------------------------------
# Precomputed grids
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def fft_freqs() -> np.ndarray:
    return np.arange(N_BINS) * BIN_HZ


@lru_cache(maxsize=None)
def _hann() -> np.ndarray:
    # periodic Hann, length N
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)


@lru_cache(maxsize=None)
def _spread_matrix() -> np.ndarray:
    """S[j, k]: linear power gain from masker bin j to maskee bin k,
    including the masker offset of bin j."""
    z = hz_to_bark(fft_freqs())
    dz = z[None, :] - z[:, None]
    gain_db = spreading_db(dz) - masker_offset_db(z)[:, None]
    return 10.0 ** (gain_db / 10.0)


@lru_cache(maxsize=None)
def _ath_power() -> np.ndarray:
    return db_spl_to_power(threshold_in_quiet_db(fft_freqs()))


# --------------------------------------------------------------------------
# Level calibration
# --------------------------------------------------------------------------
def power_to_db_spl(p):
    """Per-bin mean-square power (full-scale sine total = 0.5) -> dB SPL."""
    return FULL_SCALE_SPL + 10.0 * np.log10(2.0 * np.asarray(p) + EPS)


def db_spl_to_power(db):
    return 0.5 * 10.0 ** ((np.asarray(db) - FULL_SCALE_SPL) / 10.0)


def block_power(blocks: np.ndarray) -> np.ndarray:
    """One-sided per-bin power of Hann-windowed blocks, shape (..., N_BINS).

    Normalised so the bins sum to the block's mean-square value (Parseval with
    the window's power removed): a full-scale sine sums to 0.5.
    """
    w = _hann()
    X = np.fft.rfft(blocks * w, axis=-1)
    p = np.abs(X) ** 2 / (N * np.sum(w ** 2) / 2.0)
    p[..., 0] /= 2.0          # DC and Nyquist are not doubled
    p[..., -1] /= 2.0
    return p


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@dataclass
class PAMResult:
    """Per-frame model output. Shapes: K frames, 1025 bins, 49 bands."""
    spectrum_db: np.ndarray        # (K, 1025) input spectrum, dB SPL per bin
    masked_db: np.ndarray          # (K, 1025) signal-dependent masking only
    global_db: np.ndarray          # (K, 1025) global masking curve (incl. quiet)
    ath_db: np.ndarray             # (1025,)  threshold in quiet
    allowed_noise: np.ndarray      # (K, 49)  allowed noise energy, MDCT units
    smr_db: np.ndarray             # (K, 49)  band signal-to-mask ratio


def critical_bandwidth_hz(f):
    """Zwicker & Terhardt (1980) critical bandwidth."""
    f = np.asarray(f, dtype=np.float64)
    return 25.0 + 75.0 * (1.0 + 1.4 * (f / 1000.0) ** 2) ** 0.69


@lru_cache(maxsize=None)
def _bins_per_cb() -> np.ndarray:
    return np.maximum(critical_bandwidth_hz(fft_freqs()) / BIN_HZ, 1.0)


def global_threshold_power(p: np.ndarray, spread: np.ndarray | None = None
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Bin powers (K, 1025) -> (signal masking, global threshold) powers.

    spread: (1025, 1025) linear gains from masker bin to maskee bin,
    including the masker offset; default: the baseline's (Schroeder).

    The spread, offset masker energy is the noise a whole critical band may
    hold. Dividing by the bins per critical band turns it into a per-bin
    density, so it can be compared bin by bin with the spectrum and with the
    (per-tone) threshold in quiet.
    """
    masked = (p @ (_spread_matrix() if spread is None else spread)) / _bins_per_cb()
    return masked, masked + _ath_power()


def band_allowances(global_p: np.ndarray,
                    offsets: np.ndarray = SFB_OFFSETS_48K) -> np.ndarray:
    """Global threshold (K, 1025) -> allowed noise energy per band (K, B).

    MDCT line k is centred at (k + 0.5) * BIN_HZ, between FFT bins k and k+1;
    it takes the lower of the two thresholds. A white noise of mean-square
    sigma^2 gives each orthonormal MDCT coefficient variance sigma^2 while
    spreading sigma^2 over ~M FFT bins, so per-line allowance = M * p_bin.
    """
    line_p = np.minimum(global_p[..., :-1], global_p[..., 1:]) * M   # (K, 1024)
    out = np.empty(global_p.shape[:-1] + (len(offsets) - 1,))
    for b, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        out[..., b] = (hi - lo) * line_p[..., lo:hi].min(axis=-1)
    return out


def frame_blocks(x: np.ndarray) -> np.ndarray:
    """The (K, 2048) blocks the MDCT analyses (same padding and hop)."""
    xp = pad_signal(x)
    k = num_frames(len(x))
    idx = np.arange(k)[:, None] * HOP + np.arange(N)[None, :]
    return xp[idx]


def analyze(x: np.ndarray, mdct_coeffs: np.ndarray | None = None,
            offsets: np.ndarray = SFB_OFFSETS_48K) -> PAMResult:
    """Run the baseline PAM over a whole signal (float, full scale = 1.0)."""
    p = block_power(frame_blocks(x))
    masked, glob = global_threshold_power(p)
    allowed = band_allowances(glob, offsets)
    if mdct_coeffs is None:
        from .mdct import mdct
        mdct_coeffs = mdct(x)
    e2 = mdct_coeffs ** 2
    band_e = np.stack([e2[:, lo:hi].sum(axis=1)
                       for lo, hi in zip(offsets[:-1], offsets[1:])], axis=1)
    smr = 10.0 * np.log10((band_e + EPS) / (allowed + EPS))
    return PAMResult(
        spectrum_db=power_to_db_spl(p),
        masked_db=power_to_db_spl(masked),
        global_db=power_to_db_spl(glob),
        ath_db=threshold_in_quiet_db(fft_freqs()),
        allowed_noise=allowed,
        smr_db=smr,
    )
