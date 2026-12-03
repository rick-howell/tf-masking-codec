"""Scale-factor bands: the frequency groups that share one quantizer step.

Uses the AAC long-window scale-factor-band layout for 48 kHz (1024 lines,
49 bands). Bands are 4 lines (~94 Hz) wide at the bottom and 32 lines
(~750 Hz) wide at the top, roughly following critical-band width up to the
point where AAC caps band size to limit side information.
"""

import numpy as np

from . import FS, HOP

SFB_OFFSETS_48K = np.array([
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96,
    108, 120, 132, 144, 160, 176, 196, 216, 240, 264, 292, 320, 352, 384,
    416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832,
    864, 896, 928, 1024,
])
N_BANDS = len(SFB_OFFSETS_48K) - 1


def band_edges_hz(offsets: np.ndarray = SFB_OFFSETS_48K) -> np.ndarray:
    """Lower edge frequency of each band plus the final upper edge (Hz)."""
    return offsets * (FS / 2) / HOP


def band_of_line(offsets: np.ndarray = SFB_OFFSETS_48K) -> np.ndarray:
    """Band index for every MDCT line, shape (HOP,)."""
    return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
