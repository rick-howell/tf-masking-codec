"""Bit-level I/O and the per-frame bitstream syntax.

The full specification (with the reasoning behind each field) is in
docs/quantizer.md. In short, one frame is:

    n_active                      6 bits   bands 0 .. n_active-1 are coded;
                                           every band above is all zero
    for b in 0 .. n_active-1:
        kcode[b]                  4 bits   0 = all-zero band (nothing follows)
                                           1..15 = Rice parameter k = kcode-1
        if kcode[b] != 0:
            scale factor          first coded band: 8 bits, sf - SF_MIN
                                  later bands: signed Exp-Golomb of the
                                  difference from the previous coded band
            for each line in band:
                Rice(|q|, k)      unary(|q| >> k), then the k low bits
                sign              1 bit, only if q != 0 (1 = negative)

Frames are concatenated with no byte alignment. frame_layout() counts the
bits of a frame without writing it, and is exact: tests check that it
matches what write_frame() produces.
"""

from dataclasses import dataclass

import numpy as np

from .bands import SFB_OFFSETS_48K

N_ACTIVE_BITS = 6
KCODE_BITS = 4
K_MAX = 2 ** KCODE_BITS - 2          # kcode 1..15 -> k 0..14
SF_ABS_BITS = 8
SF_MIN = -100                        # stored scale factor range: an 8-bit
SF_MAX = SF_MIN + 2 ** SF_ABS_BITS - 1   # field covers -100 .. 155
MIN_FRAME_BITS = N_ACTIVE_BITS       # an all-zero frame


# --------------------------------------------------------------------------
# Integer codes
# --------------------------------------------------------------------------
def zigzag(d: int) -> int:
    """Signed -> unsigned: 0, -1, 1, -2, 2 ... -> 0, 1, 2, 3, 4 ..."""
    return 2 * d if d >= 0 else -2 * d - 1


def unzigzag(u: int) -> int:
    return u // 2 if u % 2 == 0 else -(u + 1) // 2


def ue_bits(u: int) -> int:
    """Length of the order-0 Exp-Golomb code for u >= 0."""
    return 2 * (u + 1).bit_length() - 1


def se_bits(d: int) -> int:
    return ue_bits(zigzag(d))


# --------------------------------------------------------------------------
# Bit writer / reader
# --------------------------------------------------------------------------
class BitWriter:
    """Collects bits MSB-first; to_bytes() zero-pads the end to a byte."""

    def __init__(self) -> None:
        self._chunks: list[str] = []
        self.n_bits = 0

    def write(self, value: int, n_bits: int) -> None:
        if n_bits == 0:
            return
        if not 0 <= value < (1 << n_bits):
            raise ValueError(f"{value} does not fit in {n_bits} bits")
        self._chunks.append(format(value, f"0{n_bits}b"))
        self.n_bits += n_bits

    def write_unary(self, n: int) -> None:
        """n ones followed by a zero."""
        self._chunks.append("1" * n + "0")
        self.n_bits += n + 1

    def write_ue(self, u: int) -> None:
        """Order-0 Exp-Golomb: (len-1) zeros, then u+1 in binary."""
        n = (u + 1).bit_length()
        self.write(0, n - 1)
        self.write(u + 1, n)

    def write_se(self, d: int) -> None:
        self.write_ue(zigzag(d))

    def write_rice(self, u: int, k: int) -> None:
        self.write_unary(u >> k)
        self.write(u & ((1 << k) - 1), k)

    def to_bytes(self) -> bytes:
        bits = "".join(self._chunks)
        bits += "0" * (-len(bits) % 8)
        arr = np.frombuffer(bits.encode("ascii"), dtype=np.uint8) - ord("0")
        return np.packbits(arr).tobytes()


class BitReader:
    def __init__(self, data: bytes) -> None:
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        self._s = (bits + ord("0")).tobytes().decode("ascii")
        self.pos = 0

    @property
    def n_bits(self) -> int:
        return len(self._s)

    def read(self, n_bits: int) -> int:
        if n_bits == 0:
            return 0
        end = self.pos + n_bits
        if end > len(self._s):
            raise EOFError("read past end of bitstream")
        v = int(self._s[self.pos:end], 2)
        self.pos = end
        return v

    def read_unary(self) -> int:
        j = self._s.find("0", self.pos)
        if j < 0:
            raise EOFError("unterminated unary code")
        n = j - self.pos
        self.pos = j + 1
        return n

    def read_ue(self) -> int:
        j = self._s.find("1", self.pos)
        if j < 0:
            raise EOFError("unterminated Exp-Golomb code")
        n_zeros = j - self.pos
        self.pos = j
        return self.read(n_zeros + 1) - 1

    def read_se(self) -> int:
        return unzigzag(self.read_ue())

    def read_rice(self, k: int) -> int:
        return (self.read_unary() << k) | self.read(k)


# --------------------------------------------------------------------------
# Frame syntax
# --------------------------------------------------------------------------
@dataclass
class FrameLayout:
    kcode: np.ndarray      # (B,) 0 = zero band, else Rice k + 1
    n_active: int          # bands 0 .. n_active-1 are transmitted
    coef_bits: int         # Rice codes + sign bits
    side_bits: int         # n_active, kcodes, scale factors
    @property
    def bits(self) -> int:
        return self.coef_bits + self.side_bits


def frame_layout(q: np.ndarray, sf: np.ndarray,
                 offsets: np.ndarray = SFB_OFFSETS_48K) -> FrameLayout:
    """Choose each band's Rice parameter and count the frame's exact size.

    For every band the k in 0..K_MAX that gives the fewest bits is chosen
    (an exhaustive search; cheap because it is vectorised over all lines).
    """
    u = np.abs(np.asarray(q, dtype=np.int64))
    ks = np.arange(K_MAX + 1)[:, None]
    line_cost = (u[None, :] >> ks) + 1 + ks                      # (K_MAX+1, 1024)
    band_cost = np.add.reduceat(line_cost, offsets[:-1], axis=1)  # (K_MAX+1, B)
    n_nonzero = np.add.reduceat((u > 0).astype(np.int64), offsets[:-1])
    best_k = np.argmin(band_cost, axis=0)
    coded = n_nonzero > 0
    kcode = np.where(coded, best_k + 1, 0)

    n_active = int(np.flatnonzero(coded)[-1] + 1) if coded.any() else 0
    coef_bits = int(np.sum((band_cost[best_k, np.arange(len(best_k))]
                            + n_nonzero)[coded]))
    side = N_ACTIVE_BITS + KCODE_BITS * n_active
    prev = None
    for b in np.flatnonzero(coded):
        s = int(sf[b])
        side += SF_ABS_BITS if prev is None else se_bits(s - prev)
        prev = s
    return FrameLayout(kcode=kcode, n_active=n_active,
                       coef_bits=coef_bits, side_bits=side)


def band_bits(q: np.ndarray, sf: np.ndarray, layout: FrameLayout,
              offsets: np.ndarray = SFB_OFFSETS_48K) -> np.ndarray:
    """Bits each band costs in the frame, shape (B,).

    Per band below n_active: its 4-bit kcode, plus for coded bands its scale
    factor (8 bits for the first, signed Exp-Golomb difference after) and its
    Rice codes and sign bits. The frame's 6-bit n_active field belongs to no
    band: band_bits(...).sum() + N_ACTIVE_BITS == layout.bits.
    """
    n_bands = len(offsets) - 1
    out = np.zeros(n_bands, dtype=np.int64)
    u = np.abs(np.asarray(q, dtype=np.int64))
    prev = None
    for b in range(layout.n_active):
        out[b] = KCODE_BITS
        kc = int(layout.kcode[b])
        if kc == 0:
            continue
        s = int(sf[b])
        out[b] += SF_ABS_BITS if prev is None else se_bits(s - prev)
        prev = s
        k = kc - 1
        ub = u[offsets[b]:offsets[b + 1]]
        out[b] += int(np.sum((ub >> k) + 1 + k) + np.count_nonzero(ub))
    return out


def write_frame(w: BitWriter, q: np.ndarray, sf: np.ndarray,
                layout: FrameLayout,
                offsets: np.ndarray = SFB_OFFSETS_48K) -> None:
    w.write(layout.n_active, N_ACTIVE_BITS)
    prev = None
    for b in range(layout.n_active):
        kc = int(layout.kcode[b])
        w.write(kc, KCODE_BITS)
        if kc == 0:
            continue
        s = int(sf[b])
        if not SF_MIN <= s <= SF_MAX:
            raise ValueError(f"scale factor {s} outside [{SF_MIN}, {SF_MAX}]")
        if prev is None:
            w.write(s - SF_MIN, SF_ABS_BITS)
        else:
            w.write_se(s - prev)
        prev = s
        k = kc - 1
        for v in q[offsets[b]:offsets[b + 1]]:
            v = int(v)
            w.write_rice(abs(v), k)
            if v:
                w.write(1 if v < 0 else 0, 1)


def read_frame(r: BitReader, offsets: np.ndarray = SFB_OFFSETS_48K
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (q, sf, coded): q (1024,), sf (B,), coded (B,) bool.

    sf is only meaningful where coded is True (zero bands carry no scale
    factor and dequantize to 0 regardless).
    """
    n_lines = int(offsets[-1])
    n_bands = len(offsets) - 1
    q = np.zeros(n_lines, dtype=np.int64)
    sf = np.zeros(n_bands, dtype=np.int64)
    coded = np.zeros(n_bands, dtype=bool)
    n_active = r.read(N_ACTIVE_BITS)
    if n_active > n_bands:
        raise ValueError(f"corrupt frame: n_active = {n_active}")
    prev = None
    for b in range(n_active):
        kc = r.read(KCODE_BITS)
        if kc == 0:
            continue
        s = r.read(SF_ABS_BITS) + SF_MIN if prev is None else prev + r.read_se()
        sf[b], coded[b], prev = s, True, s
        k = kc - 1
        for i in range(offsets[b], offsets[b + 1]):
            u = r.read_rice(k)
            if u and r.read(1):
                u = -u
            q[i] = u
    return q, sf, coded
