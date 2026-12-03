"""Tests for the kernel's derivatives and the masking-curve fit."""
from pathlib import Path

import numpy as np
import pytest

from calibration.masking_fit import PARAMS, MaskingData, fit, predict
from codec.tf_kernel import kernel_db, kernel_partials

ROOT = Path(__file__).resolve().parents[1]


def test_kernel_partials_match_finite_differences():
    rng = np.random.default_rng(0)
    x = rng.uniform(-6, 6, 200)
    a, b, w, h = 31.0, 12.0, 0.8, 1e-6
    dx, da, db, dw = kernel_partials(x, a, b, w)
    fd = lambda f: (f(+h) - f(-h)) / (2 * h)
    assert np.max(np.abs(dx - fd(lambda e: kernel_db(x + e, a, b, w)))) < 1e-6
    assert np.max(np.abs(da - fd(lambda e: kernel_db(x, a + e, b, w)))) < 1e-6
    assert np.max(np.abs(db - fd(lambda e: kernel_db(x, a, b + e, w)))) < 1e-6
    assert np.max(np.abs(dw - fd(lambda e: kernel_db(x, a, b, w + e)))) < 1e-6


def synthetic(theta, noise_db=0.0, seed=0):
    rng = np.random.default_rng(seed)
    masker = np.repeat([500.0, 1000.0, 2000.0, 4000.0], 7)
    probe = masker * np.tile([0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0], 4)
    n = len(probe)
    data = MaskingData(masker_hz=masker, probe_hz=probe, masker_db=np.full(n, -40.0),
                       bandwidth=np.full(n, 0.1), threshold_db=np.zeros(n),
                       quiet_db=np.full(n, -95.0), sd_db=np.ones(n))
    t, _ = predict(theta, data)
    return MaskingData(**{**data.__dict__, "threshold_db": t + noise_db * rng.standard_normal(n)})


def test_predict_jacobian_matches_finite_differences():
    theta = {"a": 40.0, "b": 18.0, "w": 0.5, "O": 4.0}
    data = synthetic(theta)
    _, jac = predict(theta, data)
    for col, p in enumerate(PARAMS):
        h = 1e-6
        up, _ = predict({**theta, p: theta[p] + h}, data)
        dn, _ = predict({**theta, p: theta[p] - h}, data)
        assert np.max(np.abs(jac[:, col] - (up - dn) / (2 * h))) < 1e-5


def test_fit_recovers_known_parameters():
    truth = {"a": 45.0, "b": 20.0, "w": 0.6, "O": 5.0}
    r = fit(synthetic(truth))
    for p in PARAMS:
        assert r.theta[p] == pytest.approx(truth[p], rel=0.02, abs=0.05)
    assert r.rms_db < 1e-3


def test_fixed_parameters_stay_fixed():
    r = fit(synthetic({"a": 45.0, "b": 20.0, "w": 0.6, "O": 5.0}), free=("O",))
    assert (r.theta["a"], r.theta["b"], r.theta["w"]) == (25.0, 10.0, 1.0)


def test_lab_data_loads():
    path = ROOT / "data" / "masking_summary.csv"
    if not path.exists():
        pytest.skip("lab data not present")
    from fit_masking_curves import load
    d = load(path)
    assert len(d) == 28 and set(np.unique(d.masker_hz)) == {500.0, 1000.0, 2000.0, 4000.0}
