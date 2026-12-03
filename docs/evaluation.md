# Evaluation and the codec inspector

Code: `evaluate.py`, `evaluation/metrics.py`, `evaluation/viewer_template.html`.
Tests: `tests/test_evaluation.py`.

```
python run_all.py --excerpts speech harpsichord     # encode + decode first
python evaluate.py --excerpts speech harpsichord    # tables + viewer
```

Outputs: `outputs/evaluation.md`, `outputs/evaluation.csv` and
`outputs/viewer.html`. The viewer is a self-contained page that works offline
in any browser. By default only excerpts that have been encoded are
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

## The inspector (`outputs/viewer.html`)

* **Overview heatmap** (frames × bands): NMR of model A, NMR of B − A, SMR of
  the input, bits of A, bits of B − A, or the improved PAM's per-band feature (if it sets `band_feature`). Click to select a frame
  and band; ← → step frames, ↑ ↓ step bands. It opens on the frame and band
  with the worst NMR of model A.
* **Frame view:** for the selected frame, per band: input level, both
  thresholds, measured noise and predicted floor for models A and B.
  Underneath: bits per band, side by side.
* **Readout:** for the selected band, A vs B: frame offset g, frame and band
  bits, Rice parameter, step size, input level, both thresholds, the improved-PAM feature,
  SMR, measured and predicted noise, NMR against each reference, actual rate.
* **Band over time:** the selected band across the whole excerpt (input,
  thresholds, noise of A and B), and its bits per frame.
* **Error envelope:** ±170 ms around the selected frame at 2.67 ms
  resolution, above 1.5 kHz or full band. The frame's 2048-sample window is
  shaded and detected onsets are marked. This is where pre-echo is visible:
  a 43 ms frame averages it away, so band-level views cannot show it.
* **Pre-echo table:** every detected onset with A, B and B − A. Click a row
  to jump to it.

Models A and B can be any encoded PAMs, if
they were encoded (`run_all.py --pams ...`) and evaluated
(`evaluate.py --pams ...`).
