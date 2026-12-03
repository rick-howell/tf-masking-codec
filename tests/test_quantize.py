"""Tests for the scale-factor quantizer, frame bitstream and rate loop."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from codec.bands import SFB_OFFSETS_48K, N_BANDS
from codec.bitstream import (MIN_FRAME_BITS, SF_MAX, SF_MIN, BitReader,
                             BitWriter, frame_layout, read_frame, write_frame)
from codec.mdct import mdct, imdct
from codec.psychoacoustic import analyze
from codec.quantize import (G_MAX, G_MIN, code_frame, code_frame_at,
                            code_signal, dequantize, pam_scalefactors,
                            quantize, step_size)

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = np.diff(SFB_OFFSETS_48K)


# --------------------------------------------------------------------------
# Quantizer
# --------------------------------------------------------------------------
def test_step_grid_is_1p5_db():
    assert step_size(0) == 1.0 and step_size(4) == 2.0 and step_size(-8) == 0.25
    db_per_step = 20 * np.log10(step_size(1) / step_size(0))
    assert abs(db_per_step - 1.505) < 0.01


def test_quantize_dequantize_error_at_most_half_step():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1024)
    sf = rng.integers(-20, 0, N_BANDS)
    err = x - dequantize(quantize(x, sf), sf)
    half = step_size(sf)[np.repeat(np.arange(N_BANDS), WIDTHS)] / 2
    assert np.all(np.abs(err) <= half + 1e-12)


def test_pam_scalefactor_puts_noise_just_under_allowance():
    """With |x| >> step, measured band noise is within 1.5 dB below A_b."""
    rng = np.random.default_rng(1)
    allowed = 10.0 ** rng.uniform(-8, -2, size=(400, N_BANDS))
    sf = pam_scalefactors(allowed)
    lines = np.repeat(np.arange(N_BANDS), WIDTHS)
    x = rng.standard_normal((400, 1024)) * 100 * step_size(sf)[:, lines]
    noise = np.add.reduceat((x - dequantize(quantize(x, sf), sf)) ** 2,
                            SFB_OFFSETS_48K[:-1], axis=1)
    ratio_db = 10 * np.log10(noise.mean(axis=0) / allowed.mean(axis=0))
    # predicted W * delta^2 / 12, which floor() places in [-1.5, 0] dB;
    # averaging over 400 frames keeps the random spread small
    pred_db = 10 * np.log10(WIDTHS * step_size(sf) ** 2 / 12 / allowed).mean(axis=0)
    assert np.all(np.abs(ratio_db - pred_db) < 1.0)
    assert np.all(ratio_db < 0.5) and np.all(ratio_db > -2.5)


def test_pam_scalefactor_monotone_and_clamped():
    a = np.logspace(-40, 40, 500)[:, None] * np.ones(N_BANDS)
    sf = pam_scalefactors(a)
    assert np.all(np.diff(sf, axis=0) >= 0)
    assert sf.min() == SF_MIN and sf.max() == SF_MAX


# --------------------------------------------------------------------------
# Integer codes and frame syntax
# --------------------------------------------------------------------------
def test_integer_codes_round_trip():
    vals = [0, 1, 2, 3, 7, 8, 100, 12345]
    w = BitWriter()
    for v in vals:
        w.write_ue(v)
        w.write_se(-v)
        w.write_se(v)
        for k in (0, 3, 14):
            w.write_rice(v, k)
    r = BitReader(w.to_bytes())
    for v in vals:
        assert r.read_ue() == v and r.read_se() == -v and r.read_se() == v
        for k in (0, 3, 14):
            assert r.read_rice(k) == v
    assert r.pos == w.n_bits


def _random_frame(rng, zero_frac=0.3, scale=20):
    q = np.rint(rng.laplace(0, scale, 1024)).astype(np.int64)
    zero_bands = rng.random(N_BANDS) < zero_frac
    for b in np.flatnonzero(zero_bands):
        q[SFB_OFFSETS_48K[b]:SFB_OFFSETS_48K[b + 1]] = 0
    sf = rng.integers(SF_MIN, SF_MAX + 1, N_BANDS)
    return q, sf


def test_frame_bit_count_is_exact_and_round_trips():
    rng = np.random.default_rng(2)
    w, frames = BitWriter(), []
    for i in range(30):
        q, sf = _random_frame(rng, zero_frac=i / 30, scale=10 ** rng.uniform(-1, 3))
        if i == 0:
            q[:] = 0                                   # all-zero frame
        lay = frame_layout(q, sf)
        before = w.n_bits
        write_frame(w, q, sf, lay)
        assert w.n_bits - before == lay.bits          # counter == writer
        frames.append((q, sf))
    assert frame_layout(*frames[0]).bits == MIN_FRAME_BITS     # 6-bit frame
    r = BitReader(w.to_bytes())
    for q, sf in frames:
        q2, sf2, coded = read_frame(r)
        assert np.array_equal(q2, q)
        assert np.array_equal(sf2[coded], sf[coded])
        assert np.array_equal(dequantize(q2, sf2), dequantize(q, sf))


def test_rice_parameter_is_optimal_per_band():
    rng = np.random.default_rng(3)
    q, sf = _random_frame(rng, zero_frac=0.0, scale=50)
    lay = frame_layout(q, sf)
    for b in range(N_BANDS):
        u = np.abs(q[SFB_OFFSETS_48K[b]:SFB_OFFSETS_48K[b + 1]])
        cost = [np.sum((u >> k) + 1 + k) for k in range(15)]
        assert cost[lay.kcode[b] - 1] == min(cost)


# --------------------------------------------------------------------------
# Rate loop
# --------------------------------------------------------------------------
def _frame_inputs():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(1024) * np.geomspace(1.0, 1e-3, 1024)
    sf_pam = pam_scalefactors(np.full(N_BANDS, 1e-4))
    return x, sf_pam


@pytest.mark.parametrize("budget", [MIN_FRAME_BITS, 50, 500, 1365, 2731, 10_000])
def test_rate_loop_fits_budget_with_smallest_offset(budget):
    x, sf_pam = _frame_inputs()
    f = code_frame(x, sf_pam, budget)
    assert f.bits <= budget and G_MIN <= f.g <= G_MAX
    if f.g > G_MIN:          # one step finer would not have fit
        assert code_frame_at(x, sf_pam, f.g - 1).bits > budget


@pytest.mark.parametrize("alloc", ["cbr", "global"])
@pytest.mark.parametrize("name", ["speech", "harpsichord", "castanets"])
@pytest.mark.parametrize("rate", [64_000, 96_000, 128_000])
def test_signal_meets_target_rate(name, rate, alloc):
    path = ROOT / "prepared" / f"{name}_48k_mono.wav"
    if not path.exists():
        pytest.skip("run prepare_inputs.py first")
    _, data = wavfile.read(path)
    x = data / 32768.0
    X = mdct(x)
    res = analyze(x, X)
    header = 64
    cs = code_signal(X, res.allowed_noise, rate, len(x), header_bits=header,
                     allocation=alloc)

    w = BitWriter()
    for f in cs.frames:
        write_frame(w, f.q, f.sf, f.layout)
    assert w.n_bits == cs.frame_bits.sum() <= cs.payload_bits
    total = header + 8 * len(w.to_bytes())
    assert total <= cs.target_bits                       # never over target
    if alloc == "global":
        assert total >= 0.998 * cs.target_bits           # and close to it
    else:
        # every bit not in the file was lost to a full reservoir
        assert total + cs.unused_bits >= 0.998 * cs.target_bits
        assert cs.reservoir.max() <= cs.reservoir_max
        assert cs.reservoir_max == round(0.1 * rate)
        preroll, buffer = cs.channel_buffer()
        assert preroll == 0
        assert buffer <= cs.reservoir_max + cs.payload_bits // len(cs.frames) + 1
        # causal: by every frame, no more bits used than the channel delivered
        shares = cs.payload_bits * np.arange(1, len(cs.frames) + 1) // len(cs.frames)
        assert np.all(np.cumsum(cs.frame_bits) <= shares)

    # decode from the bytes alone and compare with the encoder's own result
    r = BitReader(w.to_bytes())
    Y = np.empty_like(X)
    for i, f in enumerate(cs.frames):
        q, sf, _ = read_frame(r)
        Y[i] = dequantize(q, sf)
        assert np.array_equal(Y[i], dequantize(f.q, f.sf))
    y = imdct(Y, len(x))
    assert np.max(np.abs(y)) < 2.0                       # sane reconstruction
    if alloc == "global":
        # every non-silent frame within one 1.5 dB step of the global offset
        live = ~np.all(X == 0, axis=1)
        assert set(np.unique(cs.g[live])) <= {cs.g_global - 1, cs.g_global}


def _synthetic_signal():
    """Loud noisy first half, quiet tone second half: very uneven needs."""
    rng = np.random.default_rng(6)
    t = np.arange(96_000) / 48_000
    x = np.where(t < 1.0, 0.3 * rng.standard_normal(len(t)),
                 0.01 * np.sin(2 * np.pi * 440 * t))
    X = mdct(x)
    return x, X, analyze(x, X).allowed_noise


def test_global_allocation_follows_need_and_fits():
    x, X, A = _synthetic_signal()
    cs = code_signal(X, A, 64_000, len(x), allocation="global")
    assert cs.frame_bits.sum() <= cs.payload_bits
    assert cs.frame_bits.sum() >= cs.payload_bits - 2 * cs.frame_bits.max()
    loud, quiet = cs.frame_bits[5:40], cs.frame_bits[55:90]
    assert loud.mean() > 3 * quiet.mean()                # bits follow need
    assert np.ptp(cs.g[1:-1]) <= 1                       # same offset everywhere
    preroll, buffer = cs.channel_buffer()
    assert preroll > 0 and buffer >= preroll             # loud part needs bits early


def test_cbr_allocation_is_causal_and_saves_for_hard_frames():
    """Loud first half, quiet second: bits cannot move back in time, so the
    loud half gets about its share; the quiet half saves into the reservoir
    only up to the cap and spends the rest (refines below G)."""
    x, X, A = _synthetic_signal()
    cs = code_signal(X, A, 64_000, len(x), allocation="cbr")
    share = cs.payload_bits / len(cs.frames)
    assert cs.frame_bits[5:40].mean() <= share + cs.reservoir_max / 35 + 1
    assert cs.frame_bits.sum() + cs.unused_bits <= cs.payload_bits
    gl = code_signal(X, A, 64_000, len(x), allocation="global")
    assert cs.g[5:40].mean() > gl.g[5:40].mean()         # loud part coarser than global
    assert cs.g[55:90].mean() < cs.g[5:40].mean()        # quiet part refined


def test_cbr_frame_spends_instead_of_overflowing():
    from codec.quantize import _code_frame_cbr
    x, X, A = _synthetic_signal()
    sf = pam_scalefactors(A)
    i, budget = 70, 20_000                               # quiet frame, big budget
    f = _code_frame_cbr(X[i], sf[i], budget, G=0, spend_above=1000,
                        offsets=SFB_OFFSETS_48K)
    assert f.bits <= budget
    assert f.bits >= budget - 1000 or f.g == G_MIN
    assert f.g < 0                                       # refined below the floor


def test_global_allocation_smallest_offset_that_fits():
    from codec.quantize import pam_scalefactors, _frames_at, allocate_global
    x, X, A = _synthetic_signal()
    sf = pam_scalefactors(A)
    payload = 100_000
    frames, G = allocate_global(X, sf, payload)
    assert sum(f.bits for f in frames) <= payload
    assert sum(f.bits for f in _frames_at(X, sf, G - 1, SFB_OFFSETS_48K)) > payload
