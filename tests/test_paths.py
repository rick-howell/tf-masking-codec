"""Tests for output naming (evaluation/paths.py) and notes helpers."""

import pytest

from evaluation.paths import clear, find, labelled_stem
from notes import spaced_top


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_labelled_name_has_source_model_target_actual():
    assert labelled_stem("castanets", "improved", 64, 63.98712) == "castanets_improved_64k_63.987kbps"


def test_find_and_clear(tmp_path):
    enc, dec = tmp_path / "encoded", tmp_path / "decoded"
    assert find("speech", "baseline", 64, tmp_path) is None
    _touch(enc / "speech_baseline_64k.pac")                       # old, unlabelled
    _touch(dec / "speech_baseline_64k.wav")
    _touch(enc / "speech_baseline_64k_63.995kbps.pac")
    _touch(dec / "speech_baseline_64k_63.995kbps.wav")
    _touch(enc / "speech_baseline_640k_639.000kbps.pac")          # other condition
    pac, wav = find("speech", "baseline", 64, tmp_path)
    assert pac.name == "speech_baseline_64k_63.995kbps.pac" and wav.suffix == ".wav"
    _touch(dec / "speech_baseline_64k_63.990kbps.wav")            # a stale duplicate
    with pytest.raises(RuntimeError):
        find("speech", "baseline", 64, tmp_path)
    clear("speech", "baseline", 64, tmp_path)
    assert sorted(p.name for p in enc.iterdir()) == ["speech_baseline_640k_639.000kbps.pac"]
    assert list(dec.iterdir()) == []


def test_spaced_top_keeps_distance():
    pts = [(1.0, 5), (1.2, 9), (3.0, 4), (5.0, 1), (5.1, 8)]
    assert spaced_top(pts, 3, 0.5) == [(1.2, 9), (3.0, 4), (5.1, 8)]
