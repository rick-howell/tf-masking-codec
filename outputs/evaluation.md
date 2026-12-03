# Evaluation

Every condition is measured against both PAMs' thresholds, computed from the
input. NMR = measured quantization-noise energy minus the threshold, per band
and frame (dB); negative is below the mask. "Mean NMR" averages the linear
ratio over all bands of all non-silent frames. "Worst frame" is the highest
frame-average NMR. Pre-echo = error energy vs input energy in the 40-5 ms
before each detected onset (dB, median over onsets; lower is better),
measured above 1.5 kHz (main figure: the ear resolves timing poorly at low
frequencies) and over the full band. Deltas are medians of per-onset differences. See
evaluation/metrics.py.

## Per condition

| Excerpt | PAM | Target | Actual kb/s | Mean NMR vs base (dB) | Bands > mask vs base (%) | Worst frame vs base (dB) | Mean NMR vs impr (dB) | Bands > mask vs impr (%) | Worst frame vs impr (dB) | Pre-echo > 1.5 kHz (dB) | Pre-echo full band (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| speech | baseline | 64 | 61.101 | -5.71 | 0.76 | -2.81 | 5.34 | 23.09 | 24.34 | 7.04 | -7.04 |
| speech | baseline | 96 | 91.542 | -14.01 | 0.0 | -11.93 | -3.27 | 4.1 | 15.22 | 0.48 | -13.4 |
| speech | baseline | 128 | 121.733 | -21.31 | 0.0 | -19.28 | -10.58 | 0.96 | 8.13 | -4.85 | -22.27 |
| speech | improved | 64 | 61.101 | -4.62 | 11.75 | 0.41 | -1.71 | 33.29 | 1.39 | -1.4 | -7.28 |
| speech | improved | 96 | 91.406 | -12.63 | 0.0 | -8.39 | -10.04 | 0.0 | -7.28 | -5.22 | -14.86 |
| speech | improved | 128 | 122.18 | -20.6 | 0.0 | -17.32 | -18.28 | 0.0 | -16.29 | -7.94 | -21.43 |
| harpsichord | baseline | 64 | 56.458 | -10.48 | 0.0 | -4.54 | -7.99 | 1.39 | 10.72 | -10.38 | -13.14 |
| harpsichord | baseline | 96 | 84.446 | -17.27 | 0.0 | -11.89 | -14.9 | 0.15 | 3.62 | -11.66 | -17.72 |
| harpsichord | baseline | 128 | 112.095 | -23.79 | 0.0 | -19.17 | -21.73 | 0.02 | -4.12 | -14.66 | -22.58 |
| harpsichord | improved | 64 | 56.459 | -10.33 | 0.03 | -4.5 | -9.17 | 0.22 | -2.98 | -11.22 | -13.41 |
| harpsichord | improved | 96 | 84.448 | -17.18 | 0.0 | -11.46 | -16.07 | 0.0 | -10.45 | -11.87 | -17.8 |
| harpsichord | improved | 128 | 112.094 | -23.68 | 0.0 | -18.53 | -22.66 | 0.0 | -17.68 | -14.05 | -22.2 |
| castanets | baseline | 64 | 59.878 | -3.96 | 10.0 | -1.48 | 11.74 | 32.99 | 34.73 | -2.67 | -3.07 |
| castanets | baseline | 96 | 89.438 | -12.28 | 0.0 | -10.18 | 3.3 | 7.43 | 26.4 | -10.92 | -11.73 |
| castanets | baseline | 128 | 118.785 | -19.62 | 0.0 | -17.66 | -4.27 | 2.39 | 19.08 | -16.08 | -18.37 |
| castanets | improved | 64 | 59.872 | -2.08 | 27.71 | 1.9 | 0.52 | 45.83 | 2.99 | -5.15 | -6.41 |
| castanets | improved | 96 | 89.649 | -10.3 | 0.02 | -6.6 | -7.96 | 0.0 | -5.57 | -12.7 | -13.84 |
| castanets | improved | 128 | 118.995 | -17.56 | 0.0 | -13.72 | -15.36 | 0.0 | -13.18 | -16.91 | -19.42 |
| castanets | fitted | 64 | 59.865 | -2.27 | 20.37 | 3.19 | 0.55 | 36.67 | 7.98 | -6.16 | -7.33 |

## Improved minus baseline (same excerpt, same target rate)

Negative deltas favour the improved PAM. "Bands > mask" shows baseline -> improved.

| Excerpt | Target | Actual base | Actual impr | Δ mean NMR vs base (dB) | Bands > mask vs base (%) | Δ mean NMR vs impr (dB) | Bands > mask vs impr (%) | Δ pre-echo > 1.5 kHz (dB) | Onsets with less pre-echo > 1.5 kHz (%) | Δ pre-echo full band (dB) |
|---|---|---|---|---|---|---|---|---|---|---|
| speech | 64 | 61.101 | 61.101 | 1.08 | 0.76 -> 11.75 | -7.05 | 23.09 -> 33.29 | -6.52 | 100.0 | -0.61 |
| speech | 96 | 91.542 | 91.406 | 1.38 | 0.00 -> 0.00 | -6.77 | 4.10 -> 0.00 | -4.0 | 95.2 | -2.14 |
| speech | 128 | 121.733 | 122.18 | 0.72 | 0.00 -> 0.00 | -7.7 | 0.96 -> 0.00 | -1.42 | 81.0 | 0.15 |
| harpsichord | 64 | 56.458 | 56.459 | 0.15 | 0.00 -> 0.03 | -1.17 | 1.39 -> 0.22 | -0.52 | 80.0 | 0.09 |
| harpsichord | 96 | 84.446 | 84.448 | 0.09 | 0.00 -> 0.00 | -1.17 | 0.15 -> 0.00 | 0.62 | 40.0 | 0.45 |
| harpsichord | 128 | 112.095 | 112.094 | 0.11 | 0.00 -> 0.00 | -0.92 | 0.02 -> 0.00 | 0.69 | 10.0 | 0.38 |
| castanets | 64 | 59.878 | 59.872 | 1.88 | 10.00 -> 27.71 | -11.22 | 32.99 -> 45.83 | -2.9 | 85.2 | -2.99 |
| castanets | 96 | 89.438 | 89.649 | 1.98 | 0.00 -> 0.02 | -11.26 | 7.43 -> 0.00 | -2.18 | 77.8 | -2.98 |
| castanets | 128 | 118.785 | 118.995 | 2.06 | 0.00 -> 0.00 | -11.09 | 2.39 -> 0.00 | -1.0 | 72.2 | -1.75 |
