# Evaluation and the PAM viewer

Code: `evaluate.py`, `evaluation/metrics.py`; the viewer: `view_pam.py`,
`evaluation/pam_view.py`, `evaluation/pam_view_template.html`.
Tests: `tests/test_evaluation.py`, `tests/test_pam_view.py`.

```
python run_all.py --excerpts speech harpsichord     # encode + decode first
python evaluate.py --excerpts speech harpsichord    # tables
python view_pam.py                                  # outputs/pam_view.html
```

Outputs: `outputs/evaluation.md`, `outputs/evaluation.csv` and
`outputs/pam_view.html`. The viewer is a self-contained page that works
offline in any browser; it plays the decoded files beside it. By default only excerpts that have been encoded are
evaluated, so the held-out castanets excerpt stays out until its final run.

## Why a common reference

Each PAM's rate allocation puts the noise a fixed number of 1.5 dB steps
below *its own* threshold, so each model looks good by its own standard. The
evaluation therefore measures every encoded file against **both** the
baseline and the improved PAM's thresholds, computed from the original
input. A change that helps should look better against the improved
threshold without falling apart against the baseline's. "Vs baseline" in
particular says how much of the baseline model's idea of quality was given up.

The measurements read the submitted `.pac` and decoded `.wav` files, not the
encoder's internal state.

## Measures

All levels are dB SPL **per MDCT line** on the codec's calibration
(full-scale sine = 96 dB SPL). That puts signal, thresholds and noise on one
axis, comparable with the masking-curve plots.

| Measure | Definition |
|---|---|
| Band bits | Bits a band costs in the bitstream: its 4-bit Rice code (if below `n_active`), its scale factor and its Rice codes and sign bits (`codec.bitstream.band_bits`). Sums exactly to the frame size minus the 6-bit `n_active` field. |
| Noise, measured | Σ(X − X̂)² over the band, from the decoded coefficients. |
| Noise floor, predicted | W·Δ²/12 from the band's step size Δ = 2^(sf/4). Empty for all-zero bands, whose noise is the signal itself. |
| SMR | Input band level − threshold. |
| NMR | Measured noise − threshold. Negative means below the mask. |
| Mean NMR | 10·log10 of the mean linear noise/threshold ratio over all bands of all non-silent frames. |
| Bands > mask | Share of (frame, band) cells with NMR > 0 dB. |
| Worst frame | Highest frame-average NMR. |
| Pre-echo | Error (decoded − input) energy vs input energy in the 40–5 ms before each detected onset (dB, median over onsets). Measured above 1.5 kHz (main figure) and over the full band. |

**Onsets** are 2.67 ms blocks where the high-passed input envelope rises
≥ 10 dB above the maximum of the previous ~21 ms, above −60 dBFS, at least
50 ms apart.

**Why pre-echo is measured above 1.5 kHz.** The ear resolves timing poorly at
low frequencies (narrow auditory filters ring for ~10 ms), so smeared noise
there is less audible. Full-band figures are reported next to it; they are
dominated by low-frequency error.

**Measured vs predicted noise** in coded bands agrees to a median of −0.2 dB
(5th–95th percentile −3.6 … +1.8 dB), so the step sizes do what the
quantizer specification says.

## The PAM viewer (`outputs/pam_view.html`)

One page that shows what the improved PAM does, built by `view_pam.py`
from the input and the files in `outputs/` (nothing is re-encoded).

* **Overview:** the input level per frame, and how much stricter the improved
  allowance is than the baseline's (mean over the 49 bands), with detected
  onsets. Click or drag to choose a frame; the arrow keys step one frame
  (Shift: ten). It opens on the frame the surface changes most.
* **Readout:** the frame's time, how much stricter the allowance is (mean and
  largest band), and the bits each version spent on it at the chosen rate.
* **Masking curves:** input spectrum, baseline curve and improved curve of the
  frame, on a log-frequency axis (the report's masking figure, for any frame).
* **Surface:** the time-frequency surface ±64 ms around the frame, minus the
  baseline curve of the frame that owns each sub-block. Blue is stricter,
  orange more lenient. Click to move to that time.
* **Listen:** 1.6 s of the original, baseline and improved files around the
  frame. The original comes from `prepared/`, so it plays only in the full
  project folder.

Every canvas has a fixed height and takes its width from the page; redrawing
never changes any size, so clicking can not stretch the page.
