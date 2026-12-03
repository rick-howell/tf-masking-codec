"""Scale-factor quantizer and fixed-rate bit allocation.

The full description, with derivations, is in docs/quantizer.md.

1. Step sizes on a 1.5 dB grid. Band b uses step size
       delta_b = 2 ** (sf_b / 4)
   with an integer scale factor sf_b, so sf + 1 raises the step by 2^(1/4)
   (1.5 dB in amplitude) and the noise power by 1.5 dB.

2. Uniform mid-tread quantizer. Encoder q = round(x / delta_b); decoder
   x_hat = q * delta_b. The rounding error is at most delta/2 per line and,
   when |x| >> delta, close to uniformly distributed, so the noise energy
   per line is about delta^2 / 12.

3. PAM -> scale factors. The PAM gives A_b, the noise energy band b may hold
   (MDCT units, summed over the band's W_b lines). Equating W_b delta^2 / 12
   to A_b gives the largest inaudible step, delta_b = sqrt(12 A_b / W_b).
   It is rounded *down* onto the grid:
       sf_pam_b = floor(4 log2(delta_b)) = floor(2 log2(12 A_b / W_b))
   so the predicted noise lies between A_b / 2^(1/2) and A_b (1.5 dB below
   to 0 dB below the allowance).

4. Offset g. One integer offset g per frame is added to every band's PAM
   scale factor: sf_b = sf_pam_b + g. g = 0 puts the noise at the masking
   threshold; each step of g moves the noise in all bands by 1.5 dB, so the
   noise keeps the shape of the masking curve. Bits are counted exactly
   with the bitstream's own layout.

5. Bit allocation over the file. The file's target size is
   target_rate * duration; header and worst-case byte padding are
   subtracted. Default ("cbr"): a constant-rate channel. Every frame earns
   an equal share of the payload; bits a frame does not use go into a
   reservoir capped at RESERVOIR_SECONDS (0.1 s) of the target rate, and a
   later frame may spend them. Each frame is coded at the smallest offset
   g >= G that fits its share plus the reservoir, so easy frames save bits
   for hard ones; a frame refines below G only when the reservoir would
   otherwise overflow. G is chosen per file to keep the worst frame's noise
   as close to its threshold as possible. Alternative ("global", for
   comparison only): one offset for the whole file, which needs seconds of
   decoder buffering and so is not a fixed-rate stream. Either way the
   actual rate never exceeds the target.

The quantizer never sees the PAM itself: it only takes the allowances. Both
PAM versions therefore go through exactly this code.
"""

from dataclasses import dataclass

import numpy as np

from . import FS
from .bands import SFB_OFFSETS_48K, band_of_line
from .bitstream import (MIN_FRAME_BITS, SF_MAX, SF_MIN, FrameLayout,
                        frame_layout)

G_MIN = -40            # finest allowed: noise 60 dB below the masking curve
G_MAX = SF_MAX - SF_MIN  # coarse enough that every band quantizes to zero
RESERVOIR_SECONDS = 0.1  # bit reservoir cap, in seconds of the target rate
PAD_BITS = 7           # worst-case padding to a whole byte at end of file
EPS = 1e-30


# --------------------------------------------------------------------------
# Quantizer
# --------------------------------------------------------------------------
def step_size(sf):
    """Quantizer step for integer scale factor(s) sf: 2 ** (sf / 4)."""
    return 2.0 ** (np.asarray(sf, dtype=np.float64) / 4.0)


def _line_steps(sf: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return step_size(sf)[..., band_of_line(offsets)]


def quantize(x: np.ndarray, sf: np.ndarray,
             offsets: np.ndarray = SFB_OFFSETS_48K) -> np.ndarray:
    """MDCT coefficients (..., 1024) -> integers, q = round(x / delta_b)."""
    return np.rint(x / _line_steps(sf, offsets)).astype(np.int64)


def dequantize(q: np.ndarray, sf: np.ndarray,
               offsets: np.ndarray = SFB_OFFSETS_48K) -> np.ndarray:
    """Integers -> reconstructed coefficients, x_hat = q * delta_b."""
    return q * _line_steps(sf, offsets)


def pam_scalefactors(allowed: np.ndarray,
                     offsets: np.ndarray = SFB_OFFSETS_48K) -> np.ndarray:
    """Allowed band noise energy (..., B) -> scale factors (..., B).

    Largest grid step whose predicted noise W * delta^2 / 12 does not exceed
    the allowance: sf = floor(2 log2(12 A / W)).
    """
    widths = np.diff(offsets)
    sf = np.floor(2.0 * np.log2(12.0 * np.maximum(allowed, EPS) / widths))
    return np.clip(sf, SF_MIN, SF_MAX).astype(np.int64)


# --------------------------------------------------------------------------
# Rate loop for one frame
# --------------------------------------------------------------------------
@dataclass
class CodedFrame:
    q: np.ndarray          # (1024,) quantized integers
    sf: np.ndarray         # (B,) scale factors actually used
    layout: FrameLayout    # Rice parameters, active bands, exact bit count
    g: int                 # offset used for this frame

    @property
    def bits(self) -> int:
        return self.layout.bits


def code_frame_at(x: np.ndarray, sf_pam: np.ndarray, g: int,
                  offsets: np.ndarray = SFB_OFFSETS_48K) -> CodedFrame:
    """Quantize one frame at global offset g and measure its size."""
    sf = np.clip(sf_pam + g, SF_MIN, SF_MAX)
    q = quantize(x, sf, offsets)
    return CodedFrame(q=q, sf=sf, layout=frame_layout(q, sf, offsets), g=g)


def code_frame(x: np.ndarray, sf_pam: np.ndarray, budget: int,
               offsets: np.ndarray = SFB_OFFSETS_48K,
               g_min: int = G_MIN, g_max: int = G_MAX) -> CodedFrame:
    """Smallest g in [g_min, g_max] whose frame fits in `budget` bits.

    Bit count falls (almost always) as g rises, so bisection is used; the
    result is guaranteed to fit, because only frames that were measured to
    fit are ever returned, and g_max always fits (all bands zero).
    """
    if budget < MIN_FRAME_BITS:
        raise ValueError(f"budget {budget} < minimum frame size")
    best = code_frame_at(x, sf_pam, g_min, offsets)
    if best.bits <= budget:
        return best
    lo = g_min
    hi, best = g_max, code_frame_at(x, sf_pam, g_max, offsets)
    assert best.bits <= budget
    while hi - lo > 1:
        mid = (lo + hi) // 2
        trial = code_frame_at(x, sf_pam, mid, offsets)
        if trial.bits <= budget:
            hi, best = mid, trial
        else:
            lo = mid
    return best


# --------------------------------------------------------------------------
# Whole signal at a fixed bitrate
# --------------------------------------------------------------------------
ALLOCATIONS = ("cbr", "global")


@dataclass
class CodedSignal:
    frames: list[CodedFrame]
    budgets: np.ndarray      # (K,) bits each frame was allowed
    target_bits: int         # target_rate * duration, whole file
    payload_bits: int        # bits available to frames
    allocation: str          # "cbr" or "global"
    g_global: int | None = None   # the file-wide offset G (floor G for "cbr")
    reservoir_max: int = 0   # reservoir cap in bits ("cbr")
    reservoir: np.ndarray | None = None   # (K,) reservoir after each frame ("cbr")
    unused_bits: int = 0     # channel bits no frame could use ("cbr"):
                             # reservoir overflow + what is left at the end

    @property
    def frame_bits(self) -> np.ndarray:
        return np.array([f.bits for f in self.frames])

    @property
    def g(self) -> np.ndarray:
        return np.array([f.g for f in self.frames])

    def channel_buffer(self) -> tuple[int, int]:
        """(preroll, buffer) in bits for sending the frames over a channel
        that delivers payload_bits at a constant rate.

        preroll: bits the decoder must receive before decoding frame 0 so no
        later frame arrives late. buffer: most bits the decoder ever holds.
        A strict constant-bitrate stream would need both to stay small.

        "cbr": the channel's bits that overflow a full reservoir are fill
        that the decoder drops, so the decoder holds at most the frame's
        budget (its share plus the reservoir) and needs no preroll.
        """
        if self.allocation == "cbr":
            return 0, int(self.budgets.max())
        k = len(self.frames)
        used = np.cumsum(self.frame_bits)
        arrived = self.payload_bits * np.arange(1, k + 1) / k
        preroll = max(0.0, float(np.max(used - arrived)))
        consumed_before = np.concatenate([[0], used[:-1]])
        buffer = float(np.max(arrived + preroll - consumed_before))
        return int(np.ceil(preroll)), int(np.ceil(buffer))


def frame_shares(payload_bits: int, n_frames: int) -> np.ndarray:
    """Split payload_bits as evenly as possible (integer shares, exact sum)."""
    cum = (payload_bits * np.arange(n_frames + 1)) // n_frames
    return np.diff(cum)


def _frames_at(coeffs, sf_pam, g, offsets) -> list[CodedFrame]:
    return [code_frame_at(coeffs[i], sf_pam[i], g, offsets)
            for i in range(coeffs.shape[0])]


def allocate_global(coeffs: np.ndarray, sf_pam: np.ndarray, payload: int,
                    offsets: np.ndarray = SFB_OFFSETS_48K,
                    g_min: int = G_MIN, g_max: int = G_MAX
                    ) -> tuple[list[CodedFrame], int]:
    """One offset G for every frame: the smallest G whose frames fit the
    payload. Leftover bits then move the frames that are cheapest to refine
    to G - 1 (one 1.5 dB step finer), until nothing more fits.

    Each frame's size at G is its perceptual entropy at that noise level, so
    bits follow the PAM's needs and every frame's noise sits the same
    distance (1.5 G dB) from its own masking threshold.
    """
    def total(g):
        return sum(f.bits for f in _frames_at(coeffs, sf_pam, g, offsets))

    if total(g_min) <= payload:
        return _frames_at(coeffs, sf_pam, g_min, offsets), g_min
    lo, hi = g_min, g_max          # total(g_max) fits: every frame all-zero
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if total(mid) <= payload:
            hi = mid
        else:
            lo = mid
    frames = _frames_at(coeffs, sf_pam, hi, offsets)
    left = payload - sum(f.bits for f in frames)
    assert left >= 0
    if hi - 1 >= g_min:
        finer = _frames_at(coeffs, sf_pam, hi - 1, offsets)
        extra = np.array([a.bits - b.bits for a, b in zip(finer, frames)])
        for i in np.argsort(extra, kind="stable"):
            if extra[i] > left:
                break
            frames[i] = finer[i]
            left -= int(extra[i])
    return frames, hi


def _code_frame_cbr(x: np.ndarray, sf_pam: np.ndarray, budget: int, G: int,
                    spend_above: int, offsets: np.ndarray,
                    g_min: int = G_MIN) -> CodedFrame:
    """One frame of the "cbr" allocation.

    Coarsest step that is needed: the smallest g >= G that fits `budget`.
    If that would leave more than `spend_above` bits unused (the reservoir
    would overflow), refine: the largest g that uses at least
    budget - spend_above bits and still fits.
    """
    cache = {}

    def at(g):
        if g not in cache:
            cache[g] = code_frame_at(x, sf_pam, g, offsets)
        return cache[g]

    f = code_frame(x, sf_pam, budget, offsets, g_min=max(G, g_min))
    cache[f.g] = f
    floor = budget - spend_above
    if f.bits >= floor or f.g <= g_min:
        return f
    if at(g_min).bits < floor:          # even the finest step cannot use them
        g = g_min
    else:                               # bits fall as g rises: bisect
        lo, hi = g_min, f.g             # at(lo) >= floor > at(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if at(mid).bits >= floor:
                lo = mid
            else:
                hi = mid
        g = lo
    while at(g).bits > budget:          # guard: bit count not strictly monotone
        g += 1
    return at(g)


def _run_cbr(coeffs, sf_pam, shares, G, reservoir_max, offsets, g_min):
    frames, budgets, res = [], np.empty(len(shares), np.int64), np.empty(len(shares), np.int64)
    reservoir, unused = 0, 0
    for i in range(len(shares)):
        budget = int(shares[i] + reservoir)
        # the last frame may spend the whole reservoir: nothing comes after it
        spend_above = reservoir_max if i < len(shares) - 1 else 0
        f = _code_frame_cbr(coeffs[i], sf_pam[i], budget, G, spend_above,
                            offsets, g_min)
        frames.append(f)
        budgets[i] = budget
        left = budget - f.bits
        unused += max(0, left - reservoir_max)
        reservoir = min(left, reservoir_max)
        res[i] = reservoir
    unused += reservoir                 # left after the last frame: never used
    return frames, budgets, res, unused


def allocate_cbr(coeffs: np.ndarray, sf_pam: np.ndarray, payload: int,
                 reservoir_max: int, offsets: np.ndarray = SFB_OFFSETS_48K,
                 g_min: int = G_MIN, search: tuple[int, int] = (-4, 12)):
    """Constant-rate allocation with a capped bit reservoir.

    Frame i may spend its share of the payload plus whatever earlier frames
    left in the reservoir (at most reservoir_max bits). The decoder therefore
    never needs more than one frame plus the reservoir in its buffer.

    The floor G is chosen per file: the unconstrained global offset is a
    lower bound on how fine the frames can be, and the candidates around it
    are compared by the worst non-silent frame's g, then by the mean g
    (noise 1.5 g dB from each frame's own threshold).
    """
    shares = frame_shares(payload, coeffs.shape[0])
    live = ~np.all(coeffs == 0, axis=1)
    if not live.any():
        live[:] = True
    _, g_ref = allocate_global(coeffs, sf_pam, payload, offsets, g_min=g_min)
    best, best_key = None, None
    for G in range(max(g_min, g_ref + search[0]), g_ref + search[1] + 1):
        run = _run_cbr(coeffs, sf_pam, shares, G, reservoir_max, offsets, g_min)
        g = np.array([f.g for f in run[0]])[live]
        key = (int(g.max()), float(g.mean()))
        if best_key is None or key < best_key:
            best, best_key = (G, run), key
    G, (frames, budgets, res, unused) = best
    return frames, budgets, res, unused, G


def code_signal(coeffs: np.ndarray, allowed: np.ndarray, target_bps: float,
                length: int, header_bits: int = 0,
                offsets: np.ndarray = SFB_OFFSETS_48K,
                fs: int = FS, allocation: str = "cbr",
                reservoir_seconds: float = RESERVOIR_SECONDS,
                g_min: int = G_MIN) -> CodedSignal:
    """Quantize all frames of a signal to a fixed bitrate.

    coeffs:  (K, 1024) MDCT coefficients
    allowed: (K, B) PAM noise allowances (MDCT units)
    length:  original signal length in samples (sets the duration)
    header_bits: size of the file header, counted against the budget
    allocation:
        "cbr"     constant rate per frame + capped bit reservoir (default)
        "global"  one offset for the whole file; bits follow each frame's
                  perceptual entropy, but streaming it at a constant rate
                  needs seconds of buffering (comparison only)
    """
    if allocation not in ALLOCATIONS:
        raise ValueError(f"allocation must be one of {ALLOCATIONS}")
    n_frames = coeffs.shape[0]
    target_bits = int(np.floor(target_bps * length / fs))
    payload = target_bits - header_bits - PAD_BITS
    if payload < MIN_FRAME_BITS * n_frames:
        raise ValueError("target bitrate too low for the frame overhead")
    sf_pam = pam_scalefactors(allowed, offsets)

    if allocation == "global":
        frames, g_global = allocate_global(coeffs, sf_pam, payload, offsets,
                                           g_min=g_min)
        return CodedSignal(frames=frames,
                           budgets=np.array([f.bits for f in frames]),
                           target_bits=target_bits, payload_bits=payload,
                           allocation=allocation, g_global=g_global)

    reservoir_max = int(round(reservoir_seconds * target_bps))
    frames, budgets, res, unused, G = allocate_cbr(
        coeffs, sf_pam, payload, reservoir_max, offsets, g_min=g_min)
    return CodedSignal(frames=frames, budgets=budgets,
                       target_bits=target_bits, payload_bits=payload,
                       allocation=allocation, g_global=G,
                       reservoir_max=reservoir_max, reservoir=res,
                       unused_bits=unused)
