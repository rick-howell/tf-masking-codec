"""Tests for abx.py: binomial p-values, clip choice, scoring."""

import json

import numpy as np
import pytest

import abx


@pytest.mark.parametrize("k,n,expected", [(16, 16, 1 / 65536), (12, 16, 0.0384),
                                          (8, 16, 0.5982), (0, 16, 1.0), (9, 12, 0.0730)])
def test_binomial_p(k, n, expected):
    assert abs(abx.binom_p_at_least(k, n) - expected) < 5e-4


def test_critical_window_finds_the_difference():
    rng = np.random.default_rng(0)
    a = 0.1 * rng.standard_normal(10 * abx.FS)
    b = a.copy()
    b[6 * abx.FS:7 * abx.FS] += 0.05 * rng.standard_normal(abx.FS)   # differ at 6-7 s
    start = abx.critical_window(a, b, 4.0) / abx.FS
    assert 3.0 <= start <= 6.0                     # the 4 s window covers 6-7 s


def test_cut_fades_both_ends_equally():
    y = abx.cut(np.ones(abx.FS), 0, abx.FS // 2)
    assert y[0] == 0 and y[-1] == 0 and np.allclose(y[1000:-1000], 1)


def test_score_counts_and_preferences(tmp_path, monkeypatch):
    monkeypatch.setattr(abx, "OUT", tmp_path)
    trials = ([{"a": "baseline", "b": "improved", "x": "A", "answer": "A", "prefer": "B"}] * 12 +
              [{"a": "improved", "b": "baseline", "x": "B", "answer": "A", "prefer": "none"}] * 4)
    res = tmp_path / "r.json"
    res.write_text(json.dumps({"results": {"speech-64": trials}, "notes": ""}))
    text = abx.score(res).read_text()
    row = [l for l in text.splitlines() if l.startswith("| speech")][0]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[2] == "12 / 16" and cells[4] == "yes"
    assert cells[5:] == ["12", "0", "4"]           # improved, baseline, none
