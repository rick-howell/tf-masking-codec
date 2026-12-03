"""Encoder: audio -> PAC1 bytes at a fixed target bitrate.

    MDCT -> PAM (chosen by name) -> per-band allowances
         -> scale factors, bit allocation over frames (codec/quantize.py)
         -> frame bitstream (codec/bitstream.py) behind a header (container.py)

The PAM is the only part that differs between model versions. Each entry in
PAMS maps a name to a function f(x, mdct_coeffs) whose result has an
`allowed_noise` array of shape (K, 49). "baseline" and "improved" are the two
versions compared. Every name needs an id in container.PAM_NAMES.
"""

from dataclasses import dataclass

import numpy as np

from . import FS
from .bitstream import BitWriter, write_frame
from .container import HEADER_BITS, PAM_IDS, Header
from .mdct import mdct
from .psychoacoustic import analyze as baseline_analyze
from .psychoacoustic_improved import analyze as improved_analyze
from .psychoacoustic_improved import analyze_fitted
from .quantize import ALLOCATIONS, CodedSignal, code_signal, dequantize

PAMS = {
    "baseline": baseline_analyze,
    "improved": improved_analyze,
    "fitted": analyze_fitted,        # improved + skirts fitted to the author's ears (side experiment)
}


@dataclass
class EncodeStats:
    pam: str
    target_bps: int
    length: int                  # samples
    file_bytes: int
    header_bits: int
    side_bits: int               # n_active, kcodes, scale factors
    coef_bits: int               # Rice magnitudes + signs
    pad_bits: int                # zero bits closing the last byte
    target_bits: int             # target_bps * duration
    frames_over_mask: int        # frames coded with g > 0 (noise above mask)
    n_frames: int
    allocation: str              # "cbr" or "global"
    g_global: int | None         # offset G: floor ("cbr") or file-wide ("global")
    reservoir_max_bits: int      # "cbr": reservoir cap
    unused_bits: int             # "cbr": channel bits no frame could use (digital silence)
    preroll_bits: int            # constant-rate channel: bits needed up front
    buffer_bits: int             # constant-rate channel: decoder buffer size

    @property
    def duration(self) -> float:
        return self.length / FS

    @property
    def file_bits(self) -> int:
        return 8 * self.file_bytes

    @property
    def actual_bps(self) -> float:
        return self.file_bits / self.duration

    @property
    def compression_ratio(self) -> float:
        """Against 48 kHz 16-bit mono PCM (768 kb/s)."""
        return 16 * self.length / self.file_bits


def encode_array(x: np.ndarray, target_bps: int, pam: str = "baseline",
                 allocation: str = "cbr"
                 ) -> tuple[bytes, EncodeStats, CodedSignal, np.ndarray]:
    """Encode a float signal (full scale = 1.0, 48 kHz mono).

    Returns (file bytes, stats, the coded frames, the encoder's own
    reconstruction of the MDCT coefficients for checking the decoder).
    """
    if allocation not in ALLOCATIONS:
        raise ValueError(f"unknown allocation {allocation!r}; choose from {ALLOCATIONS}")
    if pam not in PAMS:
        raise ValueError(f"unknown PAM {pam!r}; choose from {list(PAMS)}")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("expected a non-empty mono signal")
    X = mdct(x)
    allowed = PAMS[pam](x, X).allowed_noise
    cs = code_signal(X, allowed, target_bps, len(x), header_bits=HEADER_BITS,
                     allocation=allocation)

    w = BitWriter()
    for f in cs.frames:
        write_frame(w, f.q, f.sf, f.layout)
    header = Header(fs=FS, length=len(x), target_bps=int(target_bps),
                    pam_id=PAM_IDS[pam])
    data = header.pack() + w.to_bytes()

    side = sum(f.layout.side_bits for f in cs.frames)
    preroll, buffer = cs.channel_buffer()
    coef = sum(f.layout.coef_bits for f in cs.frames)
    stats = EncodeStats(
        pam=pam, target_bps=int(target_bps), length=len(x),
        file_bytes=len(data), header_bits=HEADER_BITS, side_bits=side,
        coef_bits=coef, pad_bits=8 * len(data) - HEADER_BITS - side - coef,
        target_bits=cs.target_bits,
        frames_over_mask=int(np.sum(cs.g > 0)), n_frames=len(cs.frames),
        allocation=allocation, g_global=cs.g_global,
        reservoir_max_bits=cs.reservoir_max, unused_bits=cs.unused_bits,
        preroll_bits=preroll, buffer_bits=buffer)
    X_hat = np.array([dequantize(f.q, f.sf) for f in cs.frames])
    return data, stats, cs, X_hat
