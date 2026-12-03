"""Data for the PAM viewer page (view_pam.py): what the improved PAM does.

Everything is computed from the input and the files in outputs/; nothing is
re-encoded. Per excerpt:

  level      (K,)      input level per frame, dB re the loudest frame
  lowered    (K,)      how much stricter the improved allowance is than the
                       baseline's, dB, mean over all 49 bands (raises count as 0)
  loweredMax (K,)      the same, largest band
  onsets     list      detected onset times, s
  spectrum / baseline / improved   (K, F) dB SPL on a log-frequency grid:
                       input spectrum, baseline curve theta_k, improved
                       curve (lowest point of the surface where the frame's
                       noise lands)
  surface    (S, F)    surface T minus the owner frame's baseline curve, dB
  bits       {rate: {pam: (K,)}}  bits per frame in the encoded files
  audio      {rate: {pam: path}}  decoded files, relative to outputs/

Arrays are base64 int16 (dB x 10) or int8 (surface, dB) to keep the page small.
"""

import base64

import numpy as np

from codec import FS, HOP
from codec import tf_masking as tf
from codec.bitstream import frame_layout
from codec.decoder import decode_frames
from codec.psychoacoustic import analyze as baseline_analyze, fft_freqs
from codec.psychoacoustic_improved import analyze as improved_analyze
from evaluation.metrics import ENV_BLOCK, detect_onsets

F_LO, F_HI, N_FREQ = 40.0, 20000.0, 240        # log-frequency display grid
SURFACE_CLIP_DB = 30


def b64_i16(a, scale: float = 10.0) -> str:
    v = np.clip(np.round(np.nan_to_num(np.asarray(a, float), nan=-999.0) * scale), -32767, 32767)
    return base64.b64encode(v.astype("<i2").tobytes()).decode("ascii")


def b64_i8(a) -> str:
    v = np.clip(np.round(np.asarray(a, float)), -127, 127)
    return base64.b64encode(v.astype("i1").tobytes()).decode("ascii")


def display_grid() -> np.ndarray:
    return np.geomspace(F_LO, F_HI, N_FREQ)


def on_grid(db: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """(..., 1025) dB per FFT bin -> (..., N_FREQ) by linear interpolation."""
    f = fft_freqs()
    flat = db.reshape(-1, db.shape[-1])
    out = np.array([np.interp(grid, f, row) for row in flat])
    return out.reshape(db.shape[:-1] + (len(grid),))


def frame_bits(pac_bytes: bytes) -> np.ndarray:
    _, q, sf, _ = decode_frames(pac_bytes)
    return np.array([frame_layout(q[k], sf[k]).bits for k in range(len(q))])


def lowered_db(base_allowed: np.ndarray, impr_allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much stricter the improved allowance is than the baseline's, per
    frame: (mean over all bands, largest band), dB; raises count as 0."""
    d = np.maximum(10 * np.log10(base_allowed / impr_allowed), 0.0)
    return d.mean(axis=1), d.max(axis=1)


def excerpt_data(name: str, x: np.ndarray, X: np.ndarray, files: dict) -> dict:
    """files: {rate: {pam: (pac Path, wav name relative to outputs/)}}."""
    base, impr = baseline_analyze(x, X), improved_analyze(x, X)
    grid = display_grid()
    k_frames = X.shape[0]
    owner = tf.owner_frames(impr.surface_db.shape[0], k_frames)
    surface = impr.surface_db - base.global_db[owner]
    energy = np.sum(X ** 2, axis=1)
    level = 10 * np.log10(energy / max(energy.max(), 1e-30) + 1e-12)
    low_mean, low_max = lowered_db(base.allowed_noise, impr.allowed_noise)
    out = dict(
        K=k_frames, S=int(surface.shape[0]), hopS=HOP / FS, subS=tf.SUB / FS,
        level=b64_i16(level), lowered=b64_i16(low_mean), loweredMax=b64_i16(low_max),
        onsets=[round(float(o), 4) for o in detect_onsets(x) * ENV_BLOCK / FS],
        spectrum=b64_i16(on_grid(base.spectrum_db, grid)),
        baseline=b64_i16(on_grid(base.global_db, grid)),
        improved=b64_i16(on_grid(impr.global_db, grid)),
        ath=[round(float(v), 1) for v in on_grid(base.ath_db[None, :], grid)[0]],
        surface=b64_i8(np.clip(on_grid(surface, grid), -SURFACE_CLIP_DB, SURFACE_CLIP_DB)),
        bits={}, audio={}, kbps={})
    for rate, by_pam in files.items():
        for pam, (pac, wav, kbps) in by_pam.items():
            out["bits"].setdefault(str(rate), {})[pam] = frame_bits(pac.read_bytes()).tolist()
            out["audio"].setdefault(str(rate), {})[pam] = wav
            out["kbps"].setdefault(str(rate), {})[pam] = kbps
    return out


def page_data(excerpts: dict) -> dict:
    """excerpts: {name: excerpt_data(...)} -> the page's JSON payload."""
    return dict(freqHz=[round(float(f), 2) for f in display_grid()],
                surfaceClipDb=SURFACE_CLIP_DB, excerpts=excerpts)
