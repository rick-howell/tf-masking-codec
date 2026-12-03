# Differentiable time-frequency masking surface for a perceptual audio model (PAM)

Implementation spec. A single smooth surface M(z, t) gives the masked threshold produced by one masker in
both frequency (critical-band / Bark axis) and time (onset, duration, pre-/post-masking). It is C-infinity,
so it can be used inside autodiff, as a codec loss, or fitted to data. Several maskers combine into a global
threshold T(z, t) with the threshold in quiet.

Reference implementation: `pam_masking_net.py` (NumPy). Its checks are in `verify_model.py`, and it is the
source of truth if this document and the code ever disagree.

## 0. Conventions

| Symbol | Meaning | Unit |
|---|---|---|
| z | evaluation channel | Bark |
| t | evaluation time | ms |
| f(z) | channel centre frequency | Hz |
| L | masker level | dB SPL |

All levels are in dB. All slopes are in dB per Bark (frequency) or dB per ms (time).
The code only needs elementwise operations, so it ports to PyTorch or JAX by swapping `np.*` for the
backend's functions (`np.logaddexp` -> `torch.logaddexp`, `np.tanh` -> `torch.tanh`).

## 1. Scales and constants

Bark to Hz (Traunmuller). Valid for about 0.5..24 Bark, and singular at z = 26.28:

```
f(z)   = 1960 (z + 0.53) / (26.28 - z)
f'(z)  = 1960 * 26.81 / (26.28 - z)^2
```

ERB and the channel ratio used for time coupling:

```
ERB(f)  = 24.7 (4.37 f/1000 + 1)
rho(z)  = ERB(f(z)) / ERB(1000)
rho'(z) = (24.7 * 4.37/1000) * f'(z) / ERB(1000)
```

Threshold in quiet (Terhardt), with k = f / 1000:

```
ATH(f)  = 3.64 k^-0.8 - 6.5 exp(-0.6 (k - 3.3)^2) + 1e-3 k^4         [dB SPL]
dATH/df = (1/1000) * [ -2.912 k^-1.8 + 7.8 (k - 3.3) exp(-0.6 (k - 3.3)^2) + 4e-3 k^3 ]
```

## 2. Smooth primitives

```
softplus_kappa(x) = ln(1 + exp(kappa x)) / kappa        # implement as logaddexp(0, kappa x)/kappa
sigma(x)          = 1 / (1 + exp(-x)) = 0.5 (1 + tanh(x/2))
```

### 2.1 Smooth distance outside a box [lo, hi]

```
d(x)  = softplus(x - hi) - softplus(lo - x)
d'(x) = sigma(kappa (x - hi)) + sigma(kappa (lo - x))
```

It is approximately 0 inside the box, approximately x - hi above it, and approximately x - lo below it.
For lo == hi (a tone) it equals x - lo exactly. `d'` is about 0 on the plateau and about 1 outside.

### 2.2 Asymmetric hyperbolic kernel K(x; a, b, w)

Parameters: `a` is the slope magnitude for x < 0, `b` is the slope magnitude for x > 0, and `w` is the corner
radius. Both `a` and `b` must be > 0.

```
s     = sqrt(a b)
delta = (a - b) / (2 s)
v     = x / w + delta
R     = sqrt(1 + v^2)

K(x; a,b,w) = w * [ s + ((a - b)/2) v - ((a + b)/2) R ]
```

Properties (all tested):
- K(0) = 0, and this is the maximum (K <= 0 everywhere).
- K(x) -> -a|x| as x -> -inf, and K(x) -> -b|x| as x -> +inf.
- With a = 25, b = 10, w = 1 it reproduces Schroeder's (1979) spreading function
  `15.81 + 7.5 (x + 0.474) - 17.5 sqrt(1 + (x + 0.474)^2)` to within 0.01 dB.

Partial derivatives (needed for the coupled time term):

```
dK/dx = (a - b)/2 - ((a + b)/2) v / R

ddelta/da =  1/(2s) - (a - b) b / (4 s^3)
ddelta/db = -1/(2s) - (a - b) a / (4 s^3)

dK/da = w * [ b/(2s) + v/2 - R/2 + (dK/dx) * ddelta/da ]
dK/db = w * [ a/(2s) - v/2 - R/2 + (dK/dx) * ddelta/db ]
```

## 3. Single masker

Masker fields:

| Field | Meaning | Unit |
|---|---|---|
| zc | centre | Bark |
| B | bandwidth (0 = pure tone) | Bark |
| t0 | onset | ms |
| D | duration | ms |
| L | level | dB SPL |
| ton | tonality in [0, 1] (1 = tone-like, 0 = noise-like) | - |

Derived: `z_lo = zc - B/2`, `z_hi = zc + B/2`, `t1 = t0 + D`, `fc = f(zc)`.

### 3.1 Plateau level (value inside the masker's own box)

```
O(ton, zc) = ton (14.5 + zc) + (1 - ton) 5.5            # tone / noise masking offset (MPEG-1 style)
M_plat     = L + 10 log10( D / (D + D0) ) - O           # temporal integration: about 3 dB per doubling for D << D0
```

### 3.2 Frequency skirts

```
d_z = d(z; z_lo, z_hi, kappa_z)
a_z = s_lower                                            # lower skirt, dB/Bark
b_z = max( 24 + 230/fc - 0.2 L , s_upper_min )           # upper skirt (Terhardt), level dependent
K_z = K(d_z; a_z, b_z, w_z)
```

`b_z` depends only on the masker (zc, L), not on the evaluation channel z.

### 3.3 Time skirts, coupled to channel and duration

```
d_t    = d(t; t0, t1, kappa_t)
r_pre  = r_pre0 * rho(z)                                  # steep backward slope, dB/ms
r_post = r_min (1 + D_h / D) * rho(z)                     # shallow forward slope, dB/ms
K_t    = K(d_t; r_pre, r_post, w_t)
```

- A longer masker (larger D) makes `r_post` smaller, so the threshold decays more slowly.
- `rho(z)` makes wide, high-frequency channels recover faster than narrow, low-frequency ones.
- Setting `couple = false` replaces `rho(z)` with 1, which makes the time profile independent of channel.

### 3.4 Masked-threshold surface

```
M(z, t) = M_plat + K_z + K_t          # dB SPL
```

The normalised "net" is `N(z, t) = 10^((M - M_plat)/10)`, in (0, 1]. It is about 1 on the footprint, with smooth skirts.

## 4. Global threshold (many maskers + threshold in quiet)

With `alpha` in (0, 1] and maskers k = 1..K:

```
P(z, t) = 10^(alpha ATH(f(z)) / 10) + sum_k 10^(alpha M_k(z, t) / 10)
T(z, t) = (10 / alpha) log10 P(z, t)
```

For `alpha = 1` this is plain power addition. Smaller `alpha` makes the sum approach a max.

## 5. Analytic gradients

Let `sig_z = d'(z)` and `sig_t = d'(t)` from 2.1. Write `K_t,x`, `K_t,a`, `K_t,b` for the partials of the
time kernel evaluated at `(d_t; r_pre, r_post, w_t)`.

```
dM/dt = K_t,x * sig_t

dM/dz = K_z,x * sig_z
      + K_t,a * (r_pre0 * rho'(z))
      + K_t,b * (r_min (1 + D_h/D) * rho'(z))              # second and third terms vanish if couple = false
```

For the global threshold, with `W_k = 10^(alpha M_k / 10) / P` and `W_ath = 10^(alpha ATH / 10) / P`:

```
dT/dz = sum_k W_k dM_k/dz + W_ath * dATH_dB/dz            # dATH_dB/dz = (dATH/df) * f'(z)
dT/dt = sum_k W_k dM_k/dt                                  # ATH does not depend on t
```

## 6. Default parameters (placeholders, not fitted)

| Name | Default | Role |
|---|---|---|
| kappa_z | 8 /Bark | softplus sharpness, frequency edges |
| kappa_t | 0.5 /ms | softplus sharpness, time edges |
| s_lower | 27 dB/Bark | lower skirt slope |
| s_upper_min | 3 dB/Bark | floor for the level-dependent upper slope |
| w_z | 1 Bark | frequency kernel corner radius |
| w_t | 2 ms | time kernel corner radius |
| r_pre0 | 2.5 dB/ms | backward slope at 1 kHz |
| r_min | 0.25 dB/ms | asymptotic forward slope at 1 kHz |
| D_h | 50 ms | duration at which the forward slope doubles |
| D0 | 200 ms | temporal-integration constant |
| alpha | 0.6 | masker power-addition exponent |
| couple | true | apply ERB coupling to the time slopes |

These come from memory of the literature (Schroeder 1979, Terhardt, Zwicker and Fastl, Jesteadt et al. 1982,
Glasberg and Moore). Verify them, or fit them, before relying on absolute numbers.

## 7. Acceptance tests

Implement these before anything else. Tolerances assume float64.

1. **Kernel peak and slopes.** `K(0; a,b,w) = 0` (|err| < 1e-12). Far-field slope: `K(-1e5 - 1) - K(-1e5) = -a`
   and `K(1e5 + 1) - K(1e5) = -b` (|err| < 1e-6).
2. **Schroeder identity.** For `a=25, b=10, w=1` and `x` in [-6, 6], max |K - Schroeder| < 0.02 dB.
3. **Tone limit.** `d(z; lo=zc, hi=zc, kappa) == z - zc` to 1e-12.
4. **Gradient checks.** Compare analytic gradients to central finite differences (step 1e-5 in z, 1e-4 in t,
   random points z in [1, 20], t in [-40, 400]). Max abs error: dK/dx, dK/da, dK/db < 1e-5; dM/dz < 1e-4;
   dM/dt < 1e-5; dT/dz < 1e-4; dT/dt < 1e-5. Test both a tone and a noise burst, and a global threshold with
   at least three maskers.
5. **Coupling signature.** At `z = 10, t = 150` for a 70 dB, 100 ms tone at zc = 8, the mixed derivative
   `d2M/dz dt` is exactly 0 with `couple = false`, and non-zero (about -0.06 dB per Bark per ms) with `couple = true`.
6. **Plateau values.** With default parameters, a tone (`zc = 8, B = 0, t0 = 0, D = 100, L = 70, ton = 1`)
   has `M(8, 50) = 42.73 dB`. A 1-Bark noise burst (same, with `B = 1, ton = 0`) has `M(8, 50) = 59.73 dB`.
   Both equal `M_plat` to within 0.01 dB.

Regression values from the reference implementation (tone masker above, default parameters, tolerance 1e-3).
These guard against regressions. They are not ground truth.

| z (Bark) | t (ms) | M (dB) | dM/dz | dM/dt |
|---|---|---|---|---|
| 8 | 150 | 26.2668 | -2.2640 | -0.3480 |
| 10 | 50 | 30.1202 | -8.9225 | 0.0000 |
| 6 | -5 | 8.8621 | 23.2008 | 1.4577 |
| 12 | 250 | -76.3067 | -21.3748 | -0.5945 |

## 8. Known limitations and suggested extensions

- Forward masking here is linear in time. Measured forward masking is closer to linear in log(delta t). A drop-in
  change is to replace the post-offset branch of `d_t` by `ln(1 + softplus(t - t1)/tau)`.
- There is no cochlear compression, suppression or comodulation, and the model does not depend on listener or on
  masker-probe level difference beyond the upper-skirt slope.
- `rho(z)` with raw ERB scaling makes low channels ring for a long time. Consider clamping `rho` from below
  (for example `max(rho, 0.3)`) if that does not match data.
- The Traunmuller mapping is singular at z = 26.28, so keep z below about 24.
- Fitting targets worth considering: `s_lower`, the upper-slope constants, `r_pre0`, `r_min`, `D_h`, `D0`, `alpha`,
  and the tonality offset. Use masking data such as simultaneous and forward-masking thresholds, or an existing PAM
  output as the target.
