"""Input conversion shared by prepare_inputs.py and encode.py.

The codec works at 48 kHz mono only (codec.FS). Anything else is converted
the same way the course excerpts are prepared:

* integer PCM -> float with full scale 1.0 (16-bit / 32768, 32-bit / 2^31);
* channels averaged to mono;
* resampled to 48 kHz with a polyphase filter (scipy.signal.resample_poly,
  up/down by the reduced ratio, e.g. 160/147 for 44.1 kHz).

Levels are not normalised, so playback level is preserved.
"""

import numpy as np
from scipy.signal import resample_poly

from . import FS


def to_float(data: np.ndarray) -> np.ndarray:
    if data.dtype == np.int16:
        return data.astype(np.float64) / 32768.0
    if data.dtype == np.int32:          # 32-bit, and 24-bit as read by scipy
        return data.astype(np.float64) / 2147483648.0
    if data.dtype == np.uint8:
        return (data.astype(np.float64) - 128.0) / 128.0
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float64)
    raise ValueError(f"unsupported sample format {data.dtype}")


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def resample_to(x: np.ndarray, fs_in: int, fs_out: int = FS) -> np.ndarray:
    if fs_in == fs_out:
        return x
    g = np.gcd(int(fs_out), int(fs_in))
    return resample_poly(x, fs_out // g, fs_in // g)


def to_codec_input(data: np.ndarray, fs_in: int) -> np.ndarray:
    """Any WAV data (as read by scipy) -> float, mono, 48 kHz."""
    return resample_to(to_mono(to_float(data)), fs_in)
