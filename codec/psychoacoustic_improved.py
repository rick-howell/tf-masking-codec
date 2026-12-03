"""Improved PAM: a time-frequency masking surface.

The baseline (codec/psychoacoustic.py) spreads masking across frequency
only, and treats each 43 ms MDCT window as one instant. Here masking
spreads across frequency AND time. Frequency spreading is the baseline's,
unchanged (Schroeder spreading, tone-masking-noise offset, power sum). The
one new axis is time: maskers are placed on a 5.33 ms sub-block grid and
spread with the asymmetric kernel of codec/tf_kernel.py (steep backward,
shallow forward masking). The frame's threshold is then the lowest value
the surface allows anywhere the frame's quantization noise lands.

For a steady signal the surface is flat in time and the model returns the
baseline exactly (a test checks this). The equations are in
docs/pam_improved.md; the steps are in codec/tf_masking.py.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import FS
from .bands import SFB_OFFSETS_48K
from .mdct import N, pad_signal, sine_window
from .psychoacoustic import (EPS, PAMResult, _ath_power, _hann,
                             band_allowances, block_power, fft_freqs,
                             frame_blocks, global_threshold_power, hz_to_bark,
                             masker_offset_db, power_to_db_spl,
                             threshold_in_quiet_db)
from . import tf_masking as tf
from .tf_kernel import kernel_db, temporal_gains

FEATURE_LABEL = "Allowance lowered by temporal masking (0 to 20 dB)"


@dataclass(frozen=True)
class TFParams:
    """Parameters of the temporal axis (slopes at 1 kHz, ERB-scaled)."""
    pre_db_per_ms: float = 2.5       # backward-masking slope
    post_db_per_ms: float = 2.0      # forward-masking slope (in warped time)
    post_tau_ms: float = 10.0        # forward masking: linear -> log time
    corner_ms: float = 2.0           # kernel corner radius w_t
    sharpness_per_ms: float = 0.5    # softplus sharpness kappa_t at box edges
    rho_floor: float = 1.0           # never slower than at 1 kHz (conservative)
    alpha: float = 8.0               # soft-maximum exponent across time
    max_lag_blocks: tuple = (-16, 192)   # lags evaluated (then trimmed)
    gain_floor: float = 1e-3         # drop lags whose gain is below this everywhere
    env_min_bins: int = 4            # envelope band: at least 4 short bins (750 Hz)
    env_min_bark: float = 1.0        # ... and at least 1 Bark
    freq_slopes: tuple | None = None # (a, b, w) frequency skirts; None: Schroeder (baseline)


DEFAULT = TFParams()
# Frequency skirts fitted to the author's masking curves (fit_masking_curves.py,
# outputs/masking_fit.md): lower slope a, upper slope b (dB/Bark), corner w
# (Bark; at the fit's lower bound). Used only by the "fitted" variant.
FITTED_SLOPES = (54.92, 19.88, 0.05)
FITTED = TFParams(freq_slopes=FITTED_SLOPES)


@dataclass
class ImprovedResult(PAMResult):
    allowed_simultaneous: np.ndarray = field(default=None)   # (K, 49) baseline allowance
    band_feature: np.ndarray | None = field(default=None)    # (K, 49) see FEATURE_LABEL
    surface_db: np.ndarray | None = field(default=None)      # (S, 1025) T(i, s), dB SPL


# --------------------------------------------------------------------------
# Cached grids (depend only on parameters)
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _gains_and_lags(params: TFParams) -> tuple[np.ndarray, np.ndarray]:
    lags = np.arange(params.max_lag_blocks[0], params.max_lag_blocks[1] + 1)
    g = temporal_gains(fft_freqs(), lags, 1000.0 * tf.SUB / FS,
                       params.pre_db_per_ms, params.post_db_per_ms,
                       params.post_tau_ms, params.corner_ms, params.sharpness_per_ms,
                       params.rho_floor)
    keep = g.max(axis=0) >= params.gain_floor
    return g[:, keep], lags[keep]


@lru_cache(maxsize=None)
def _spread(params: TFParams) -> np.ndarray | None:
    """Frequency spreading gains; None keeps the baseline's matrix."""
    if params.freq_slopes is None:
        return None
    z = hz_to_bark(fft_freqs())
    gain_db = kernel_db(z[None, :] - z[:, None], *params.freq_slopes) - masker_offset_db(z)[:, None]
    return 10.0 ** (gain_db / 10.0)


@lru_cache(maxsize=None)
def _envelope_maps(params: TFParams) -> tuple[np.ndarray, np.ndarray]:
    short_hz = np.arange(tf.SHORT_BINS) * FS / tf.SUB
    band_of_short = tf.envelope_bands(hz_to_bark(short_hz), params.env_min_bins,
                                      params.env_min_bark)
    short_of_long = np.minimum(np.rint(fft_freqs() * tf.SUB / FS).astype(int),
                               tf.SHORT_BINS - 1)
    return band_of_short, band_of_short[short_of_long]


@lru_cache(maxsize=None)
def _window_weights() -> tuple[np.ndarray, np.ndarray]:
    """(analysis Hann power, synthesis sine power) per sub-block."""
    return tf.subblock_weights(_hann()), tf.subblock_weights(sine_window(N))


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def tf_surface(x: np.ndarray, frame_power: np.ndarray,
               params: TFParams = DEFAULT) -> np.ndarray:
    """(S, 1025) time-frequency masking threshold (power, incl. quiet)."""
    k = frame_power.shape[0]
    band_of_short, band_of_long = _envelope_maps(params)
    analysis_w, _ = _window_weights()
    xp = pad_signal(x)
    eta = tf.envelope(tf.short_time_power(xp, band_of_short), k, analysis_w)
    maskers = tf.masker_spectra(frame_power, eta, band_of_long)
    masked, _ = global_threshold_power(maskers, _spread(params))   # frequency spreading
    gains, lags = _gains_and_lags(params)
    return tf.spread_in_time(masked, gains, lags, params.alpha) + _ath_power()


def analyze(x: np.ndarray, mdct_coeffs: np.ndarray | None = None,
            offsets: np.ndarray = SFB_OFFSETS_48K,
            params: TFParams = DEFAULT) -> ImprovedResult:
    """Run the improved PAM over a whole signal (float, full scale = 1.0)."""
    x = np.asarray(x, dtype=np.float64)
    p = block_power(frame_blocks(x))
    _, glob_sim = global_threshold_power(p, _spread(params))
    surface = tf_surface(x, p, params)
    _, noise_w = _window_weights()
    glob = tf.frame_threshold(surface, p.shape[0], noise_w)

    allowed_sim = band_allowances(glob_sim, offsets)
    allowed = band_allowances(glob, offsets)
    if mdct_coeffs is None:
        from .mdct import mdct
        mdct_coeffs = mdct(x)
    band_e = np.add.reduceat(mdct_coeffs ** 2, offsets[:-1], axis=1)
    lowered_db = 10.0 * np.log10(allowed_sim / allowed)
    return ImprovedResult(
        spectrum_db=power_to_db_spl(p),
        masked_db=power_to_db_spl(np.maximum(glob - _ath_power(), 0.0)),
        global_db=power_to_db_spl(glob),
        ath_db=threshold_in_quiet_db(fft_freqs()),
        allowed_noise=allowed,
        smr_db=10.0 * np.log10((band_e + EPS) / (allowed + EPS)),
        allowed_simultaneous=allowed_sim,
        band_feature=np.clip(lowered_db / 20.0, 0.0, 1.0),
        surface_db=power_to_db_spl(surface).astype(np.float32),
    )


def analyze_fitted(x: np.ndarray, mdct_coeffs: np.ndarray | None = None,
                   offsets: np.ndarray = SFB_OFFSETS_48K) -> ImprovedResult:
    """The improved PAM with frequency skirts fitted to the author's ears
    (a separate experiment; not part of the baseline/improved comparison)."""
    return analyze(x, mdct_coeffs, offsets, params=FITTED)
