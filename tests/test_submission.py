"""Tests for the submission packer (make_submission.py)."""
from make_submission import ROOT, is_excluded, overleaf_files, submission_files


def test_exclusion_rules():
    for rel in [".git/config", ".venv/Lib/site.py", "codec/__pycache__/x.pyc",
                "FinalProject_submission.zip", "outputs/abx_fitted.html",
                "Brandenburg_mp3_aac.pdf", "AI-Native Audio Codec Project.html"]:
        assert is_excluded(rel), rel
    for rel in ["codec/encoder.py", "outputs/pam_view.html", "report/paper.pdf",
                "prepared/speech_48k_mono.wav", "27_castanets_single_tone_rhythm_stereo.wav",
                "outputs/decoded/speech_baseline_64k_61.101kbps.wav"]:
        assert not is_excluded(rel), rel


def test_submission_has_code_and_report():
    rel = {p.relative_to(ROOT).as_posix() for p in submission_files()}
    assert {"README.md", "requirements.txt", "encode.py", "decode.py", "run_all.py",
            "codec/encoder.py", "report/main.tex"} <= rel
    assert not any(r.startswith((".git/", ".venv/")) for r in rel)


def test_overleaf_files_present():
    names = {p.name for p in overleaf_files(ROOT / "report")}
    assert {"main.tex", "refs.bib", "jaes.cls"} <= names
