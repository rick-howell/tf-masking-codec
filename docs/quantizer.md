# Quantizer, bitstream and bit allocation

This document specifies what happens between the psychoacoustic model (PAM)
and the bits on disk. Code: `codec/quantize.py` (quantizer, bit
allocation) and `codec/bitstream.py` (bit I/O and the frame syntax). Tests:
`tests/test_quantize.py`.

The design borrows AAC's *structure* (scale factors on a 1.5 dB grid, a
global gain searched by a rate loop, differentially coded scale factors) but
not its Huffman tables, short blocks, TNS or power-law quantizer. All of it
is written from scratch; no existing audio encoder is called.

**The quantizer only sees the PAM's per-band noise allowances.** It never
calls the PAM itself. The baseline and the improved PAM therefore go through
exactly the same quantization, allocation and storage, so any difference in
the results comes from the PAM.

---

## 1. Inputs and outputs

For each frame *k* (2048-sample window, hop 1024):

| Input | Shape | Meaning |
|---|---|---|
| `X[k]` | 1024 | MDCT coefficients (orthonormal, signal full scale = 1.0) |
| `A[k]` | 49 | PAM allowance: noise energy band *b* may hold, in MDCT units, summed over the band |
| offset g | 1 | how far the noise sits from the threshold (sections 5–6) |

Output per frame: integer coefficients `q` (1024), integer scale factors `sf`
(49), and the frame's bits. The decoder rebuilds `X̂ = q · Δ(sf)`.

The 49 bands are the AAC 48 kHz long-window scale-factor bands
(`codec/bands.py`), *W_b* = 4 … 96 lines wide.

---

## 2. Step sizes on a 1.5 dB grid

Every band uses a single step size, set by an integer scale factor:

    Δ_b = 2^(sf_b / 4)

Raising sf by 1 multiplies the step by 2^(1/4) = 1.19, which is +1.5 dB in
amplitude and +1.5 dB in noise power. Four steps double Δ (+6 dB). Storing
small integers instead of real-valued step sizes keeps side information
cheap, and the 1.5 dB resolution is fine compared with the accuracy of any
masking model.

Stored scale factors are limited to −100 … 155 (an 8-bit field), i.e.
Δ from 2^−25 to 2^38.75.

## 3. The quantizer

Uniform mid-tread quantizer (zero is a reconstruction level):

    encoder:  q_i = round(x_i / Δ_b)          (round half to even, np.rint)
    decoder:  x̂_i = q_i · Δ_b

The error x − x̂ is never more than Δ/2. When |x| is much larger than Δ the
error is close to uniform on [−Δ/2, Δ/2], so the noise energy is

    per line:  Δ² / 12
    per band:  W_b · Δ_b² / 12

Bands where every |x| < Δ/2 quantize to all zeros. Their "noise" is then the
band's own energy (the band is simply dropped), which can be anything from 0
up to W·Δ²/4 (+4.8 dB over the uniform-noise estimate).

AAC's power-law quantizer (|q| = |x/Δ|^0.75) was left out on purpose. Uniform
rounding keeps the link between Δ and the noise energy exact, so it is easy
to state and check that the noise follows the PAM.

## 4. From PAM allowance to scale factor

Setting the predicted band noise equal to the allowance,

    W_b · Δ_b² / 12 = A_b   →   Δ_b = √(12 · A_b / W_b)

gives the largest step that the PAM considers inaudible. It is rounded
**down** onto the grid, so the predicted noise never exceeds the allowance:

    sf_pam,b = floor( 4 · log2 Δ_b ) = floor( 2 · log2(12 · A_b / W_b) )

The predicted noise then lies between 1.5 dB below and exactly at A_b
(0.75 dB below on average). (`pam_scalefactors()`)

The chain from masking curve to bits is therefore:

    PAM global masking curve (per FFT bin)
      → band allowance A_b = W_b × (minimum of the curve in the band)   [psychoacoustic.py]
      → step size Δ_b = √(12 A_b / W_b)                                 [quantize.py]
      → scale factor sf_b = floor(4 log2 Δ_b) + g                       [quantize.py]
      → integers q = round(X / Δ_b)                                     [quantize.py]
      → Rice-coded bits                                                 [bitstream.py]

## 5. The global offset g

The PAM scale factors make the noise *just inaudible*, but the bits that
takes rarely match the budget. A single integer **offset g** is added to all
bands of a frame:

    sf_b = sf_pam,b + g

* g = 0: noise at the masking threshold (−1.5 … 0 dB).
* g > 0: every band 1.5·g dB **above** threshold (audible in principle).
* g < 0: every band 1.5·|g| dB **below** threshold (safety margin).

Because the same offset goes to every band, the noise keeps the *shape* of
the masking curve. Only its level moves. This is where the PAM decides how
bits are spread across frequency.

g ranges over [G_MIN, G_MAX] = [−40, 255]. G_MIN puts the noise 60 dB under
the masking curve (finer is pointless); at G_MAX every band quantizes to
zero and a frame costs 6 bits. Every trial counts bits **exactly**, using
the same layout the writer uses (`frame_layout()`); a test checks that the
count equals what is actually written.

## 6. Bit allocation over the file (fixed rate)

With a target rate R (64, 96 or 128 kb/s) and an input of L samples:

    target bits       T = floor(R · L / 48000)
    payload for frames P = T − header bits − 7 (worst-case byte padding)

### Constant-rate allocation (default, `allocation="cbr"`)

A constant-rate channel with a small bit reservoir (`allocate_cbr()`):

1. **Shares.** Every frame earns the same share of P (64 kb/s ≈ 1365 bits,
   96 kb/s = 2048 bits, 128 kb/s ≈ 2731 bits per 1024 samples).
2. **Reservoir.** Bits a frame leaves unused carry over to later frames, up
   to a cap of **0.1 s of the target rate** (6400 / 9600 / 12 800 bits).
   Frame *i* may spend its share plus the reservoir; bits can only move
   forward in time, never back. The decoder therefore never holds more than
   one budget (share + reservoir) and needs no preroll.
3. **Floor offset G.** Each frame is coded at the smallest g ≥ G that fits
   its budget (bisection, `code_frame()`). A frame that needs less than its
   budget at G stops there and saves the rest for harder frames (onsets,
   dense passages). Only when saving would overflow the full reservoir does
   it refine below G and spend the bits itself (`_code_frame_cbr()`).
4. **Choosing G.** The global offset of the unconstrained allocation (below)
   is a lower bound on how fine the frames can be. The encoder tries G from
   4 steps finer to 12 steps coarser than it and keeps the G whose **worst
   non-silent frame** has the smallest g, then the smallest mean g. One
   number per file, the same rule for both PAMs.
5. **The last frame** may spend the whole reservoir, since nothing follows.

**What can't be spent.** In digital silence (the first 26 frames, 0.54 s,
of every prepared excerpt, and the last 0.62 s of the harpsichord) nothing
can use the share: the reservoir fills and the rest of the channel's bits
are lost (in a real stream they would be fill bits). These *unusable bits*
are why the actual rates sit a few per cent below the targets; they are
reported per file (`EncodeStats.unused_bits`, `run_all.py`). Silence is
identical for both PAMs, so it does not affect the comparison.

Every non-silent frame's noise then sits about 1.5·G dB from its own
threshold, except where a run of hard frames empties the reservoir and has
to go coarser (g > G), or a run of easy frames fills it and goes finer
(g < G). A PAM change that raises or lowers a frame's overall allowance
changes how much that frame saves or borrows, so it does change the result.

### Global allocation (`allocation="global"`, comparison only)

The earlier scheme, **one offset G for the whole file** (`allocate_global()`):
the smallest G for which all frames fit in P, then leftover bits move the
cheapest frames to G − 1. Every frame's noise then sits the same distance
from its own threshold and bits follow need anywhere in the file, but
streaming it at a constant rate needs up to 2.6 s of preroll
(`CodedSignal.channel_buffer()`). That is not a fixed-rate codec, so it is
kept only to show what the reservoir cap costs; the CBR allocation uses it
to find the starting point for G.

## 7. File format and frame bitstream syntax

A `.pac` file is a 17-byte header (`codec/container.py`) followed by the
frames:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 B | magic `PAC1` |
| 4 | 4 B | sample rate in Hz (uint32 LE); must be 48000 |
| 8 | 4 B | signal length L in samples (uint32 LE); frame count K = ceil(L/1024) + 1 |
| 12 | 4 B | target bitrate in bit/s (uint32 LE); label only |
| 16 | 1 B | PAM id (0 = baseline); label only |
| 17 | … | K frames, then zero bits to the next whole byte |

The 136 header bits and the end padding count toward the file's size and
actual bitrate. The allocation subtracts them from the budget up front.

Frames are written back to back with no byte alignment. Bits are MSB first.

| Field | Size | Meaning |
|---|---|---|
| `n_active` | 6 bits | bands 0 … n_active−1 follow; all higher bands are zero |
| *for each band b < n_active:* | | |
| `kcode` | 4 bits | 0 = all-zero band, nothing else follows; 1…15 = Rice parameter k = kcode − 1 |
| *if kcode ≠ 0:* scale factor | 8 bits / Exp-Golomb | first coded band: sf − (−100) in 8 bits; later coded bands: difference from the previous coded band's sf, signed Exp-Golomb |
| *for each line in the band:* | | |
| magnitude | Rice(\|q\|, k) | unary(\|q\| >> k): that many 1s and a 0, then the k low bits of \|q\| |
| sign | 1 bit | only if q ≠ 0; 1 = negative |

Details:

* **Rice parameter.** For each band the encoder tries k = 0…14 and keeps
  the cheapest (exhaustive, vectorised). Rice codes suit MDCT magnitudes,
  which are roughly Laplacian, and need no stored tables.
* **Signed Exp-Golomb.** A difference d is zig-zag mapped
  (0, −1, 1, −2, 2 … → 0, 1, 2, 3, 4 …) to u, then written as
  floor(log2(u+1)) zeros followed by u+1 in binary. A difference of 0 costs
  1 bit; ±1 costs 3 bits.
* **All-zero bands** cost 4 bits (inside n_active) or nothing (above
  n_active) and carry no scale factor. The decoder outputs zeros there.
* An all-zero frame is the 6-bit field `n_active = 0`.

The decoder needs nothing but these bits and the header's L: no PAM, no
allowances, no g. `codec/decoder.py` does not import the encoder or the
PAM, and a test checks this.

## 8. Measured behaviour (baseline PAM)

Tuning excerpts (castanets is held out), constant-rate allocation. Actual
rate counts the whole file. g statistics exclude digitally silent frames.

| Excerpt | Target kb/s | Actual kb/s | Unusable bits | Floor G | Frames at G / finer / coarser | g range | Mean g: cbr / global | Decoder buffer | Side info |
|---|---|---|---|---|---|---|---|---|---|
| speech | 64 | 61.10 | 28 991 | −1 | 59 % / 41 % / 0 % | −36 … −1 | −3.8 / −4.1 | 0.121 s | 19 % |
| speech | 96 | 91.54 | 44 582 | −7 | 67 % / 33 % / 0 % | −40 … −7 | −9.5 / −10.0 | 0.121 s | 13 % |
| speech | 128 | 121.73 | 62 669 | −12 | 68 % / 32 % / 0 % | −40 … −12 | −14.6 / −15.4 | 0.121 s | 11 % |
| harpsichord | 64 | 56.46 | 75 423 | −2 | 34 % / 66 % / 0 % | −40 … −2 | −10.4 / −10.7 | 0.121 s | 19 % |
| harpsichord | 96 | 84.45 | 115 542 | −7 | 28 % / 72 % / 0 % | −40 … −7 | −16.0 / −16.7 | 0.121 s | 14 % |
| harpsichord | 128 | 112.10 | 159 041 | −12 | 37 % / 63 % / 0 % | −40 … −12 | −20.6 / −22.1 | 0.121 s | 11 % |

Reading the table:

* **No frame is coded above its threshold** (none coarser than G, and G < 0
  everywhere), so even at 64 kb/s the baseline's mask is met with 1.5 dB
  (speech) to 3 dB (harpsichord) to spare in the hardest frames.
* **Unusable bits are the digital silence.** Speech loses 0.54 s of leading
  silence (≈ 26 frames × share, less the reservoir it fills); the
  harpsichord also ends in 0.62 s of silence. That is the whole gap between
  target and actual rate.
* **The fixed rate costs little.** The mean offset is 0.3–1.5 steps
  (0.5–2 dB) coarser than with the unconstrained global allocation, while
  the decoder buffer drops from up to 2.6 s to 0.12 s.

**Noise vs. prediction.** In coded bands, the measured noise relative to
1.5·g dB below the allowance has percentiles 5/25/50/75/95 % =
−4.5 / −2.0 / −1.0 / −0.2 / +1.1 dB over all nine conditions (measured with the earlier global allocation; the quantizer itself is unchanged). The predicted
range is −1.5 … 0 dB. The spread comes from narrow bands (4 lines gives a
noisy estimate) and lines near the dead zone. So the noise follows the
PAM's allowances to within about ±1.5 dB for most bands.

**SNR is not a useful quality measure here.** Bands the PAM rates as masked
are dropped entirely. For harpsichord and castanets most of the remaining
error energy sits in such all-zero bands. Compare PAM versions with
noise-to-mask ratios and listening, not SNR.

## 9. Parameters

| Name | Value | Where |
|---|---|---|
| Scale-factor resolution | 1.5 dB (Δ = 2^(sf/4)) | `quantize.step_size` |
| Scale-factor range | −100 … 155 | `bitstream.SF_MIN/SF_MAX` |
| Rice parameter range | k = 0 … 14 | `bitstream.K_MAX` |
| Offset range | −40 … 255 | `quantize.G_MIN/G_MAX` |
| Bit allocation | cbr (constant share + reservoir) | `code_signal(allocation=...)` |
| Bit reservoir cap | 0.1 s of the target rate | `quantize.RESERVOIR_SECONDS` |
| Search range for the floor G | −4 … +12 around the global offset | `allocate_cbr(search=...)` |
| End-of-file padding allowance | 7 bits | `quantize.PAD_BITS` |

## 10. Known limitations

* **Side information is 10–18 %** of the bits (4-bit kcodes for nearly
  all 49 bands plus scale factors). Run-length coding of kcodes, as AAC's
  section data does, would save some of that. It costs the same for both
  PAMs, so the comparison is unaffected.
* **One offset for all bands.** Allocation cannot move bits between bands
  except through the PAM's allowances. That is intended, so that the PAM
  alone decides the spectral shape of the noise.
* **Bits cannot move back in time.** With a 0.1 s reservoir, a hard
  passage early in a file cannot borrow from an easy one later; it can only
  use what earlier frames saved. Digital silence wastes its share (fill).
* **Clipping.** The castanets excerpt peaks at −0.33 dBFS, so coding noise
  can push a few samples past full scale (1 sample at 128 kb/s). The
  decoder clips them and `run_all.py` counts them.
* **Rice coding is less efficient than AAC's Huffman tables**, so quality
  at a given rate will be below a real AAC encoder's.
* **No temporal adaptation.** One long window per frame, so pre-echo on
  transients (castanets) is expected at low rates.
