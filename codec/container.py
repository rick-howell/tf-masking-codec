"""File container: a fixed 17-byte header followed by the frame bitstream.

    offset  size  field
    0       4     magic b"PAC1"
    4       4     sample rate (Hz), uint32 little-endian      -- must be 48000
    8       4     signal length L (samples), uint32           -- sets frame count
    12      4     target bitrate (bit/s), uint32              -- label only
    16      1     PAM id (0 baseline, 1 improved, 2 fitted) -- label only
    17      ...   frames 0 .. K-1 (codec/bitstream.py), K = ceil(L / 1024) + 1,
                  then zero bits up to the next whole byte

The decoder needs only the sample rate and L; target rate and PAM id are
there so every file says what it is. All header and padding bits count
towards the file's actual bitrate.
"""

import struct
from dataclasses import dataclass

MAGIC = b"PAC1"
_HEADER = struct.Struct("<4sIIIB")
HEADER_BYTES = _HEADER.size
HEADER_BITS = 8 * HEADER_BYTES

PAM_NAMES = {0: "baseline", 1: "improved", 2: "fitted"}
PAM_IDS = {v: k for k, v in PAM_NAMES.items()}


@dataclass
class Header:
    fs: int
    length: int
    target_bps: int
    pam_id: int

    @property
    def pam_name(self) -> str:
        return PAM_NAMES.get(self.pam_id, f"unknown({self.pam_id})")

    def pack(self) -> bytes:
        return _HEADER.pack(MAGIC, self.fs, self.length, self.target_bps,
                            self.pam_id)

    @classmethod
    def unpack(cls, data: bytes) -> "Header":
        if len(data) < HEADER_BYTES:
            raise ValueError("file too short for header")
        magic, fs, length, target, pam_id = _HEADER.unpack_from(data)
        if magic != MAGIC:
            raise ValueError(f"not a PAC1 file (magic {magic!r})")
        return cls(fs=fs, length=length, target_bps=target, pam_id=pam_id)
