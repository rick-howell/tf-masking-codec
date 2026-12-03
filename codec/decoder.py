"""Decoder: PAC1 bytes -> audio.

Uses only the header, the frame syntax, dequantization and the IMDCT.
It does not import the encoder, the PAM or the rate loop, and needs no
information other than the file itself.
"""

import numpy as np

from . import FS
from .bitstream import BitReader, read_frame
from .container import HEADER_BYTES, Header
from .mdct import M, imdct, num_frames
from .quantize import dequantize


def decode_frames(data: bytes) -> tuple[Header, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a PAC1 file into its quantized frames.

    Returns (header, q (K, 1024), sf (K, B), coded (K, B)). sf is only
    meaningful where coded is True.
    """
    hdr = Header.unpack(data)
    if hdr.fs != FS:
        raise ValueError(f"unsupported sample rate {hdr.fs}")
    reader = BitReader(data[HEADER_BYTES:])
    n_frames = num_frames(hdr.length)
    q = np.empty((n_frames, M), dtype=np.int64)
    sf, coded = [], []
    for k in range(n_frames):
        q[k], s, c = read_frame(reader)
        sf.append(s)
        coded.append(c)
    if reader.n_bits - reader.pos >= 8:
        raise ValueError(f"{reader.n_bits - reader.pos} unread bits after "
                         f"the last frame (corrupt file?)")
    return hdr, q, np.array(sf), np.array(coded)


def decode_bytes(data: bytes) -> tuple[np.ndarray, Header]:
    """Returns (float signal, full scale = 1.0, length L) and the header."""
    hdr, q, sf, _ = decode_frames(data)
    coeffs = dequantize(q, sf)
    return imdct(coeffs, hdr.length), hdr


def to_pcm16(y: np.ndarray) -> tuple[np.ndarray, int]:
    """Float -> 16-bit PCM (same scaling as the inputs), with clip count."""
    pcm = np.round(y * 32768.0)
    clipped = int(np.sum((pcm > 32767) | (pcm < -32768)))
    return np.clip(pcm, -32768, 32767).astype(np.int16), clipped
