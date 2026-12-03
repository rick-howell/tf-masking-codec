"""Fit the masking kernel's frequency skirts to measured masking curves.

Data: the author's masking-curves lab (October 2026). Bands of noise 10 %
wide at 500, 1000, 2000 and 4000 Hz, -40 dBFS, simultaneous with a pure
tone probe; thresholds by a 2-down/1-up staircase. Levels are dBFS (the
playback chain was not calibrated).

Model of the masked threshold of probe p (dBFS):

    M_p = L - O + K(d_p; a, b, w)            masker-induced threshold
    d_p = box_distance(z_p, z_lo, z_hi)       Bark distance outside the band
    T_p = 10 log10(10^(M_p/10) + 10^(Q_p/10)) power sum with the measured
                                              threshold in quiet Q_p

Parameters theta = (a, b, w, O): lower slope, upper slope (dB/Bark), corner
(Bark), and the offset of the threshold below the masker level (dB). The
kernel is smooth with exact derivatives (codec.tf_kernel.kernel_partials),
so the fit is a Gauss-Newton / trust-region least-squares problem with an
analytic Jacobian. With (a, b, w) = (25, 10, 1) the kernel is the baseline
PAM's Schroeder spreading function.

All functions are pure; reading the CSV is done by the caller.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from codec.psychoacoustic import hz_to_bark
from codec.tf_kernel import box_distance, kernel_db, kernel_partials

PARAMS = ("a", "b", "w", "O")
SCHROEDER = {"a": 25.0, "b": 10.0, "w": 1.0}
EDGE_SHARPNESS = 8.0          # 1/Bark, softplus sharpness at the band edges
LOWER_BOUNDS = {"a": 0.5, "b": 0.5, "w": 0.05, "O": -40.0}
UPPER_BOUNDS = {"a": 200.0, "b": 200.0, "w": 10.0, "O": 40.0}


@dataclass(frozen=True)
class MaskingData:
    """One row per (masker, probe) condition."""
    masker_hz: np.ndarray
    probe_hz: np.ndarray
    masker_db: np.ndarray        # masker level, dBFS
    bandwidth: np.ndarray        # fraction of the centre frequency (0.10)
    threshold_db: np.ndarray     # measured masked threshold, dBFS
    quiet_db: np.ndarray         # threshold in quiet at the probe, dBFS
    sd_db: np.ndarray            # spread of the staircase reversals, dB

    def subset(self, mask: np.ndarray) -> "MaskingData":
        return MaskingData(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))

    def __len__(self) -> int:
        return len(self.probe_hz)


@dataclass
class FitResult:
    theta: dict                  # fitted (and fixed) parameter values
    se: dict                     # standard errors of the free parameters
    rms_db: float                # root-mean-square residual
    residuals: np.ndarray
    free: tuple


def band_distance(data: MaskingData) -> np.ndarray:
    """Smooth Bark distance of each probe outside its masker's band."""
    lo = hz_to_bark(data.masker_hz * (1 - data.bandwidth / 2))
    hi = hz_to_bark(data.masker_hz * (1 + data.bandwidth / 2))
    return box_distance(hz_to_bark(data.probe_hz), lo, hi, EDGE_SHARPNESS)


def predict(theta: dict, data: MaskingData) -> tuple[np.ndarray, np.ndarray]:
    """Predicted masked thresholds (dBFS) and their Jacobian (n, 4),
    columns in PARAMS order."""
    a, b, w, o = (theta[p] for p in PARAMS)
    d = band_distance(data)
    m = data.masker_db - o + kernel_db(d, a, b, w)
    _, dk_da, dk_db, dk_dw = kernel_partials(d, a, b, w)
    pm, pq = 10.0 ** (m / 10.0), 10.0 ** (data.quiet_db / 10.0)
    t = 10.0 * np.log10(pm + pq)
    share = pm / (pm + pq)                           # dT/dM
    jac = share[:, None] * np.stack([dk_da, dk_db, dk_dw, -np.ones_like(d)], axis=1)
    return t, jac


def fit(data: MaskingData, free: tuple = PARAMS, start: dict | None = None) -> FitResult:
    """Least-squares fit of the free parameters; the others stay at `start`
    (default: Schroeder's slopes and corner, O = 0)."""
    theta = {**SCHROEDER, "O": 0.0, **(start or {})}
    cols = [PARAMS.index(p) for p in free]

    def unpack(x):
        return {**theta, **dict(zip(free, x))}

    def residual(x):
        return predict(unpack(x), data)[0] - data.threshold_db

    def jacobian(x):
        return predict(unpack(x), data)[1][:, cols]

    sol = least_squares(residual, [theta[p] for p in free], jac=jacobian,
                        bounds=([LOWER_BOUNDS[p] for p in free],
                                [UPPER_BOUNDS[p] for p in free]))
    res = sol.fun
    dof = max(len(res) - len(free), 1)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * (res @ res) / dof
    return FitResult(theta=unpack(sol.x),
                     se=dict(zip(free, np.sqrt(np.diag(cov)))),
                     rms_db=float(np.sqrt(np.mean(res ** 2))),
                     residuals=res, free=tuple(free))


def leave_one_masker_out(data: MaskingData, free: tuple = PARAMS) -> dict:
    """Prediction error on each masker when fitted on the other three.

    Returns {masker_hz: rms_db} for the given free parameters."""
    out = {}
    for f in np.unique(data.masker_hz):
        held = data.masker_hz == f
        r = fit(data.subset(~held), free)
        pred, _ = predict(r.theta, data.subset(held))
        out[float(f)] = float(np.sqrt(np.mean((pred - data.threshold_db[held]) ** 2)))
    return out
