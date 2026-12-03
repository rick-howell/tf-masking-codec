"""Measurements on encoded files, against a common reference.

Each PAM judges its own output as "noise at G steps below my threshold", so
the models cannot be compared on their own terms. Here every condition is
measured against the *same* thresholds: the baseline PAM's and the improved
PAM's, both computed from the original input.

Levels are expressed per MDCT line in dB SPL, on the codec's calibration
(full-scale sine = 96 dB SPL), so signal, thresholds and noise share one axis
with the masking-curve plots. A band energy E (MDCT units, summed over W
lines) is shown as power_to_db_spl(E / (W * M)): the per-FFT-bin power that
the PAM's per-line allowance M * p_bin corresponds to.

Per frame k and band b:
  signal_db     band energy of the input
  thr_db[pam]   the PAM's band allowance
  noise_db      measured quantization error energy, sum (X - X_hat)^2
  floor_db      noise predicted from the step size, W * delta^2 / 12
                (NaN for all-zero bands, whose noise is the signal itself)
  bits          bits the band costs in the bitstream (codec.bitstream.band_bits)
  SMR = signal - threshold,  NMR = noise - threshold  (dB)

Pre-echo: onsets are found in the input's high-passed energy envelope
(2.67 ms blocks). For each onset the error (decoded - input) energy in the
40 ms to 5 ms before it is compared with the input energy in the same window.
Pre-masking covers roughly the last 5-20 ms before an onset, so noise in
this window that is far above the input is the classic pre-echo. It is
measured twice: above 1.5 kHz (zero-phase 4th-order Butterworth high-pass on
both error and input; the main figure, since the ear resolves timing poorly
at low frequencies) and full band.
"""

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from codec.bands import SFB_OFFSETS_48K
from codec.bitstream import N_ACTIVE_BITS, band_bits, frame_layout
from codec.decoder import decode_frames
from codec.encoder import PAMS
from codec.mdct import M, mdct
from codec.psychoacoustic import power_to_db_spl
from codec.quantize import dequantize, pam_scalefactors, step_size

WIDTHS = np.diff(SFB_OFFSETS_48K)
ENV_BLOCK = 128                     # samples, 2.67 ms at 48 kHz
REF_PAMS = ("baseline", "improved")
HP_HZ = 1500.0                      # pre-echo is measured above this (and full band)
EPS = 1e-30


def band_db(energy: np.ndarray) -> np.ndarray:
    """Band energy (K, B), MDCT units -> dB SPL per line."""
    return power_to_db_spl(np.asarray(energy) / (WIDTHS * M))


def band_energy(X: np.ndarray) -> np.ndarray:
    return np.add.reduceat(X ** 2, SFB_OFFSETS_48K[:-1], axis=-1)


# --------------------------------------------------------------------------
# Input-side data, shared by all conditions of one excerpt
# --------------------------------------------------------------------------
@dataclass
class Reference:
    name: str
    x: np.ndarray                    # input, float, full scale 1.0
    X: np.ndarray                    # (K, 1024) MDCT of the input
    signal_db: np.ndarray            # (K, B)
    allowed: dict                    # pam -> (K, B) allowance, MDCT units
    thr_db: dict                     # pam -> (K, B) dB SPL per line
    feature: np.ndarray              # (K, B) improved PAM band_feature (zeros if none)
    live: np.ndarray                 # (K,) frame not digitally silent
    env_db: np.ndarray               # (n_blocks,) input energy envelope, dBFS
    env_hf_db: np.ndarray            # (n_blocks,) same, above 1.5 kHz
    onsets: np.ndarray               # block indices of detected onsets


def envelope_db(x: np.ndarray, block: int = ENV_BLOCK,
                highpass: bool = False) -> np.ndarray:
    if highpass:
        x = np.diff(x, prepend=x[:1])
    n = len(x) // block
    e = np.mean(x[:n * block].reshape(n, block) ** 2, axis=1)
    return 10 * np.log10(e + 1e-12)


def highpass(x: np.ndarray, hz: float = HP_HZ) -> np.ndarray:
    sos = butter(4, hz, btype="highpass", fs=48000, output="sos")
    return sosfiltfilt(sos, x)


def detect_onsets(x: np.ndarray, rise_db: float = 10.0, floor_db: float = -60.0,
                  look_blocks: int = 8, min_gap_blocks: int = 19) -> np.ndarray:
    """Blocks where the high-passed envelope jumps >= rise_db above the
    maximum of the previous ~21 ms, above an absolute floor, at least
    ~50 ms apart."""
    env = envelope_db(x, highpass=True)
    onsets, last = [], -10 ** 9
    for b in range(look_blocks, len(env)):
        before = env[b - look_blocks:b].max()
        if env[b] >= floor_db and env[b] - before >= rise_db and b - last >= min_gap_blocks:
            onsets.append(b)
            last = b
    return np.array(onsets, dtype=int)


def reference(name: str, x: np.ndarray) -> Reference:
    X = mdct(x)
    allowed, thr = {}, {}
    feature = None
    for pam in REF_PAMS:
        res = PAMS[pam](x, X)
        allowed[pam] = res.allowed_noise
        thr[pam] = band_db(res.allowed_noise)
        if pam == "improved":
            feature = getattr(res, "band_feature", None)
    if feature is None:
        feature = np.zeros_like(X[:, :len(WIDTHS)])
    return Reference(name=name, x=x, X=X, signal_db=band_db(band_energy(X)),
                     allowed=allowed, thr_db=thr, feature=feature,
                     live=~np.all(X == 0, axis=1),
                     env_db=envelope_db(x), env_hf_db=envelope_db(highpass(x)),
                     onsets=detect_onsets(x))


# --------------------------------------------------------------------------
# One encoded condition
# --------------------------------------------------------------------------
@dataclass
class Condition:
    excerpt: str
    pam: str
    target_kbps: int
    file_bytes: int
    actual_kbps: float
    bits: np.ndarray                 # (K, B)
    frame_bits: np.ndarray           # (K,)
    coded: np.ndarray                # (K, B) bool
    rice_k: np.ndarray               # (K, B), -1 for all-zero bands
    sf: np.ndarray                   # (K, B)
    g: np.ndarray                    # (K,) offset vs own PAM (median over bands)
    noise_db: np.ndarray             # (K, B) measured
    floor_db: np.ndarray             # (K, B) predicted, NaN if band not coded
    err_env_db: np.ndarray           # (n_blocks,) decoded - input, dBFS
    err_env_hf_db: np.ndarray        # (n_blocks,) same, above 1.5 kHz
    nmr_db: dict = field(default_factory=dict)       # ref pam -> (K, B)
    pre_echo_db: np.ndarray = None   # (n_onsets,) above 1.5 kHz
    pre_echo_full_db: np.ndarray = None   # (n_onsets,) full band


def condition(ref: Reference, pac_path: Path, wav_path: Path, pam: str,
              target_kbps: int) -> Condition:
    data = Path(pac_path).read_bytes()
    hdr, q, sf, coded = decode_frames(data)
    K, B = sf.shape
    bits = np.zeros((K, B), dtype=np.int64)
    rice_k = np.full((K, B), -1, dtype=np.int64)
    frame_bits = np.zeros(K, dtype=np.int64)
    for k in range(K):
        lay = frame_layout(q[k], sf[k])
        bits[k] = band_bits(q[k], sf[k], lay)
        frame_bits[k] = lay.bits
        assert bits[k].sum() + N_ACTIVE_BITS == lay.bits
        rice_k[k] = np.where(lay.kcode > 0, lay.kcode - 1, -1)
    X_hat = dequantize(q, sf)
    noise = band_energy(ref.X - X_hat)
    floor = np.where(coded, WIDTHS * step_size(sf) ** 2 / 12.0, np.nan)

    sf_pam = pam_scalefactors(ref.allowed[pam] if pam in ref.allowed
                              else PAMS[pam](ref.x, ref.X).allowed_noise)
    diff = np.where(coded, sf - sf_pam, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-zero frames
        g = np.nanmedian(diff, axis=1)
        floor_db = band_db(floor)

    _, pcm = wavfile.read(wav_path)
    y = pcm.astype(np.float64) / 32768.0
    err = y[:len(ref.x)] - ref.x
    err_hf = highpass(err)

    cond = Condition(
        excerpt=ref.name, pam=pam, target_kbps=target_kbps,
        file_bytes=len(data), actual_kbps=8 * len(data) / (hdr.length / hdr.fs) / 1000,
        bits=bits, frame_bits=frame_bits, coded=coded, rice_k=rice_k, sf=sf,
        g=g, noise_db=band_db(noise), floor_db=floor_db,
        err_env_db=envelope_db(err), err_env_hf_db=envelope_db(err_hf))
    for r in REF_PAMS:
        cond.nmr_db[r] = cond.noise_db - ref.thr_db[r]
    cond.pre_echo_db = pre_echo(ref, err_hf, highpass(ref.x))
    cond.pre_echo_full_db = pre_echo(ref, err, ref.x)
    return cond


def pre_echo(ref: Reference, err: np.ndarray, sig: np.ndarray,
             start_ms: float = 40.0, end_ms: float = 5.0) -> np.ndarray:
    """Error vs input energy (dB) in the window before each onset."""
    out = []
    b0 = int(round(start_ms / (1000 * ENV_BLOCK / 48000)))
    b1 = int(round(end_ms / (1000 * ENV_BLOCK / 48000)))
    for b in ref.onsets:
        lo, hi = (b - b0) * ENV_BLOCK, (b - b1) * ENV_BLOCK
        if lo < 0:
            continue
        e = np.mean(err[lo:hi] ** 2)
        s = np.mean(sig[lo:hi] ** 2)
        out.append(10 * np.log10((e + 1e-12) / (s + 1e-9)))
    return np.array(out)


# --------------------------------------------------------------------------
# Summary numbers
# --------------------------------------------------------------------------
def summarize(ref: Reference, c: Condition) -> dict:
    live = ref.live
    row = dict(excerpt=c.excerpt, pam=c.pam, target_kbps=c.target_kbps,
               actual_kbps=round(c.actual_kbps, 3), file_bytes=c.file_bytes,
               g_median=float(np.nanmedian(c.g[live])))
    for r in REF_PAMS:
        nmr = c.nmr_db[r][live]
        lin = 10 ** (nmr / 10)
        row[f"nmr_mean_db_vs_{r}"] = round(float(10 * np.log10(lin.mean())), 2)
        row[f"bands_over_mask_pct_vs_{r}"] = round(float(100 * np.mean(nmr > 0)), 2)
        frame_nmr = 10 * np.log10(lin.mean(axis=1))
        row[f"worst_frame_nmr_db_vs_{r}"] = round(float(frame_nmr.max()), 2)
    row["onsets"] = int(len(c.pre_echo_db))
    for key, v in (("pre_echo_median_db", c.pre_echo_db),
                   ("pre_echo_full_median_db", c.pre_echo_full_db)):
        row[key] = round(float(np.median(v)), 2) if len(v) else None
    return row
