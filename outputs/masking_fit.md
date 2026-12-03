# Kernel fitted to the author's masking curves

28 masked thresholds (4 noise maskers, 10 % bandwidth, -40 dBFS). Least squares with the kernel's exact Jacobian. ± is one standard error.

| Parameter | Fitted (a, b, w, O free) | Baseline (Schroeder) |
|---|---|---|
| a | 54.9 ± 22.6 | 25.0 (fixed) |
| b | 19.9 ± 3.1 | 10.0 (fixed) |
| w | 0.1 ± 0.2 | 1.0 (fixed) |
| O | 5.7 ± 3.2 | 23.0 ± 2.3 |
| RMS residual (dB) | 6.0 | 10.4 |

a, b: lower and upper slope (dB/Bark); w: corner (Bark); O: threshold below the masker level (dB).

## Leave one masker out (RMS prediction error, dB)

| Held-out masker | Baseline (O fitted on the other three) | Fitted kernel |
|---|---|---|
| 500 Hz | 9.1 | 5.4 |
| 1000 Hz | 11.5 | 7.0 |
| 2000 Hz | 11.9 | 8.8 |
| 4000 Hz | 8.9 | 4.7 |
| Mean | 10.4 | 6.5 |
