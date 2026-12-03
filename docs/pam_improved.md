# Improved PAM: a time-frequency masking surface

Code: `codec/psychoacoustic_improved.py` (wiring and parameters),
`codec/tf_masking.py` (sub-block steps), `codec/tf_kernel.py` (kernel and
temporal gains). Tests: `tests/test_pam_improved.py`, `tests/test_tf_masking.py`,
`tests/test_tf_kernel.py`. Registered in the encoder as `improved` (header PAM id 1).

Everything outside the PAM (MDCT, quantizer, bit allocation, bitstream,
decoder) is identical for both versions.

## The one change

The baseline spreads masking across **frequency** only, and treats each
2048-sample (43 ms) MDCT window as a single instant: a burst in the last
quarter of the window masks noise in the first quarter as if they were
simultaneous. The improved PAM spreads masking across **frequency and
time** with one surface. Its frequency side is the baseline, unchanged; the
new axis is time.

The kernel family is the author's (`docs/masking_surface_spec.md`). With slopes 25 and 10 dB/Bark and corner
1 Bark it reproduces the baseline's spreading function (Schroeder 1979) to
within 0.01 dB, so the baseline's frequency spreading is one slice of the
surface, and the surface with time removed *is* the baseline.

## Hypothesis

**H1.** Because the baseline treats each 43 ms window as simultaneous, it
allows quantization noise ahead of onsets where nothing masks it. A
time-frequency masking surface lowers the allowances only where noise would
precede its masker. At matched bitrates this moves bits from steady
passages into onset frames, and should

1. reduce pre-echo (error energy just before onsets) on speech;
2. leave steady material (the harpsichord) essentially unchanged;
3. matter most at 64 kb/s, less at 96 and 128 kb/s.

**H0.** No measurable or audible difference.

## Equations

Frame $k$: $p_k(j)$ is the power of FFT bin $j$ (2048-point Hann), $z_j$ its Bark value.

**Baseline (unchanged).**

$$S(\Delta z)=15.81+7.5(\Delta z+0.474)-17.5\sqrt{1+(\Delta z+0.474)^2},\qquad O(z)=6.025+0.275z$$

$$m_k(i)=\frac{1}{N_{cb}(i)}\sum_j p_k(j)\,10^{[S(z_i-z_j)-O(z_j)]/10},\qquad \theta_k(i)=m_k(i)+q(i)$$

$$A_k(b)=W_b\,M\min_{\ell\in b}\min\{\theta_k(\ell),\theta_k(\ell+1)\}$$

**Kernel.**

$$K(x;a,b,w)=w\Big[s+\tfrac{a-b}{2}v-\tfrac{a+b}{2}\sqrt{1+v^2}\Big],\qquad s=\sqrt{ab},\quad v=\frac{x}{w}+\frac{a-b}{2s}$$

$K(0)=0$ is the maximum; the slope tends to $a$ for $x\to-\infty$ and $-b$ for $x\to+\infty$. $K(\Delta z;25,10,1)=S(\Delta z)$ to 0.01 dB.

**Improved.**

1. *Sub-blocks* of $\Delta=256$ samples (5.33 ms); frame $k$'s window covers $s=4k\ldots4k+7$; $\kappa(s)$ is the frame whose window centre is nearest (its middle four sub-blocks).
2. *Temporal envelope.* $E(e,s)$: power of a 256-point Hann FFT in envelope band $e$ (bands of at least 4 short bins = 750 Hz and 1 Bark; 11 bands).
$$\eta(e,s)=\frac{E(e,s)}{\bar E_{\kappa(s)}(e)},\qquad \bar E_k(e)=\frac{\sum_{s'\in\mathcal W_k}h_{s'}E(e,s')}{\sum_{s'\in\mathcal W_k}h_{s'}}$$
with $h_s$ the long Hann window's power in sub-block $s$, so a steady signal has $\eta=1$.
3. *Masker spectrum per sub-block:* $P(j,s)=p_{\kappa(s)}(j)\,\eta(e(j),s)$.
4. *Frequency spreading (baseline):* $m(i,s)=\frac{1}{N_{cb}(i)}\sum_j P(j,s)\,10^{[S(z_i-z_j)-O(z_j)]/10}$.
5. *Temporal gains.* A masker fills the box $[0,\Delta]$; at lag $n$ the maskee is at $t_n=(n+\tfrac12)\Delta$:
$$d(n)=\tau\ln\!\Big(1+\frac{\mathrm{sp}_{\kappa_t}(t_n-\Delta)}{\tau}\Big)-\mathrm{sp}_{\kappa_t}(-t_n),\qquad \mathrm{sp}_\kappa(x)=\tfrac{1}{\kappa}\ln(1+e^{\kappa x})$$
$$\rho(f)=\max\!\Big(\frac{\mathrm{ERB}(f)}{\mathrm{ERB}(1\,\mathrm{kHz})},\rho_{\min}\Big),\qquad G_i(n)=10^{K(d(n);\,r_{pre}\rho_i,\,r_{post}\rho_i,\,w_t)/10}$$
6. *Combination across time* (normalised soft maximum):
$$T(i,s)=\left[\frac{\sum_n\big(G_i(n)\,m(i,s-n)\big)^{\alpha_t}}{\sum_n G_i(n)^{\alpha_t}}\right]^{1/\alpha_t}+q(i)$$
7. *Frame threshold.* The frame's quantization noise follows the synthesis window's power, $\hat v_s=\overline{w^2}_s/\max\overline{w^2}$:
$$\tilde\theta_k(i)=\min_{s\in\mathcal W_k}\frac{T(i,s)}{\hat v_s}$$
and $A_k(b)$ is the baseline formula with $\tilde\theta_k$.

**Reduction to the baseline.** A steady signal has $\eta\equiv1$, so $T(i,s)=\theta_k(i)$; at the window centre $\hat v_s=1$, so $\tilde\theta_k=\theta_k$. Checked by `test_steady_tone_gives_the_baseline` (< 0.01 dB).

## Parameters

| Symbol | Value | Why |
|---|---|---|
| $\Delta$ | 256 samples, 5.33 ms | 4 per hop; short enough to resolve the 5–20 ms of backward masking |
| $r_{pre}$ | 2.5 dB/ms at 1 kHz | author's spec |
| $r_{post}$, $\tau$ | 2.0 dB/ms in log-warped time, $\tau$ = 10 ms | forward masking decays roughly linearly in log time over ~200 ms (spec §8 extension); gives about −8, −18, −32, −44, −57 dB at 8, 19, 51, 99, 200 ms |
| $w_t$ | 2 ms | author's spec |
| $\kappa_t$ | 0.5 /ms | author's spec |
| $\rho_{\min}$ | 1.0 | never credit more temporal masking than at 1 kHz (conservative); faster above |
| $\alpha_t$ | 8 | soft maximum across time; a steady sound cut into blocks must not mask more than uncut |
| envelope bands | ≥ 4 short bins and ≥ 1 Bark | stable short-time power estimates |

None of these was fitted to the test excerpts. They are assumptions taken from
the general shape of published pre- and post-masking data and should be
cited as such.

### Departures from the spec, and why

* **$\alpha$ direction.** $\frac{10}{\alpha}\log_{10}\sum10^{\alpha M/10}$ approaches the *maximum* as $\alpha\to\infty$; below 1 it adds more than a power sum. Across time a soft maximum is needed; across frequency the baseline's power sum ($\alpha=1$) is kept.
* **Duration terms dropped** ($D_0$ integration, $D_h$ in the forward slope): fixed sub-blocks cannot tell a long masker from a short one, and the integration term would take ~16 dB off every 5 ms block.
* **Forward slope** 0.25 dB/ms linear → 2 dB/ms log-warped: the linear slope credited nearly full masking 5–10 ms after an offset and, with the ERB floor at 0.3, kept low frequencies masked for half a second after a click.

## Behaviour

Steady signals: a 1 kHz tone gives the baseline exactly; stationary white
noise gives allowances 1.1 dB lower on average (the model sees the noise's
own random 5 ms fluctuations as temporal structure).

Tuning excerpts (`run_all.py`, `evaluate.py`; castanets held out):

| Excerpt | Rate | Actual kb/s (base / impr) | Δ pre-echo > 1.5 kHz | Onsets with less pre-echo | Δ mean NMR vs baseline threshold | Bands over baseline mask |
|---|---|---|---|---|---|---|
| speech | 64 | 61.101 / 61.101 | −6.5 dB | 100 % | +1.1 dB | 0.8 → 11.8 % |
| speech | 96 | 91.542 / 91.406 | −4.0 dB | 95 % | +1.4 dB | 0 → 0 % |
| speech | 128 | 121.733 / 122.180 | −1.4 dB | 81 % | +0.7 dB | 0 → 0 % |
| harpsichord | 64 | 56.458 / 56.459 | −0.5 dB | 80 % | +0.2 dB | 0 → 0.03 % |
| harpsichord | 96 | 84.446 / 84.448 | +0.6 dB | 40 % | +0.1 dB | 0 → 0 % |
| harpsichord | 128 | 112.095 / 112.094 | +0.7 dB | 10 % | +0.1 dB | 0 → 0 % |

The trade the hypothesis predicts is visible: on speech the improved model
asks for more bits at onsets, so at a fixed rate every other frame gets a
little less (about 1 dB less margin against the baseline's own threshold),
and at 64 kb/s 12 % of bands end up above the baseline's mask. Whether the
cleaner onsets are worth the slightly noisier steady passages is the
listening question.

## Held-out excerpt

Castanets is held out. Parameters come from the spec and the general shape
of published masking data; the two changes to the spec (forward slope, ρ
floor) were made after checking synthetic signals (a steady tone, white
noise, a noise burst after silence) and the allowances on the tuning
excerpts. Castanets has not been encoded or analysed with this model. Run `run_all.py --final` once, after the model is frozen.

**Frozen** on 2026-12-03 at 16:45 (America/New_York), with the parameters
above, after the blind ABX on the tuning excerpts and before castanets was
encoded for the first time.

## Held-out result and listening

Castanets, encoded once after the freeze (`run_all.py --excerpts castanets`):

| Rate | Δ pre-echo > 1.5 kHz | Onsets with less pre-echo | Δ mean NMR vs baseline threshold | Bands over baseline mask |
|---|---|---|---|---|
| 64 | −2.9 dB | 85 % | +1.9 dB | 10.0 → 27.7 % |
| 96 | −2.2 dB | 78 % | +2.0 dB | 0 → 0.02 % |
| 128 | −1.0 dB | 72 % | +2.1 dB | 0 → 0 % |

Blind ABX at 64 kb/s, 12 trials each (`outputs/abx_results*.md`): speech
8/12 (p = 0.194), harpsichord 6/12 (p = 0.613), castanets 12/12
(p = 0.0002, improved preferred blind in all 12).

## Side experiment: skirts fitted to the author's ears

PAM `fitted` (header id 2) is the improved PAM with the frequency skirts
fitted to the author's masking curves, `(a, b, w) = (54.92, 19.88, 0.05)`
(`FITTED_SLOPES`), in place of Schroeder's. Castanets at 64 kb/s:
59.865 kb/s, bands over the baseline mask 20.4 % (house surface 27.7 %),
pre-echo −6.2 dB (house −5.2 dB). Blind ABX, house vs fitted, 12 trials:
10/12 correct (p = 0.019), preferred fitted 8, house 0, none 4. Chosen after
the main results; preliminary.
