"""Build the course submission: FinalProject_submission.zip.

Usage:  python make_submission.py [--check]

Packs everything the assignment asks for -- source code, the encoded and
decoded files for both PAMs, the prepared inputs and the EBU originals they
come from, the results, the figures, the listening results, and the report
(PDF, LaTeX source and an Overleaf archive) -- and leaves out what is not
ours to hand in or can be rebuilt: the Python environment, caches, git
data, the reference papers, the assignment page, and the ABX pages (they
embed audio; abx.py rebuilds them).

--check unpacks the zip into a temporary folder and runs the test suite
there, to make sure the submission works on its own.

Run report/make_tables.py and report/make_figures.py and rebuild the PDF
first if the results changed.
"""

import argparse
import fnmatch
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_NAME = "FinalProject_submission.zip"
OVERLEAF_NAME = "report_overleaf.zip"

# path patterns (relative, forward slashes) left out of the submission
EXCLUDE = [
    ".git/*", ".venv/*", ".vscode/*", ".pytest_cache/*", "*__pycache__*",
    "*.zip",                                   # earlier builds; the Overleaf zip is rebuilt
    "outputs/abx*.html",                       # embed audio; rebuilt by abx.py
    "Brandenburg_mp3_aac.pdf", "applsci-09-02854-v3.pdf",   # reference papers
    "AI-Native Audio Codec Project.html",      # the assignment page
    "report/*.aux", "report/*.bbl", "report/*.blg", "report/*.log", "report/*.out",
]
# files that make up the Overleaf project
OVERLEAF = ["main.tex", "refs.bib", "jaes.cls", "jaes.bst", "cuted.sty", "orcidlink.sty",
            "figures/*.png", "tables/*.tex"]


def is_excluded(rel: str, patterns: list[str] = EXCLUDE) -> bool:
    """True if a relative path (forward slashes) matches any pattern."""
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


def submission_files(root: Path = ROOT) -> list[Path]:
    """Every file under root that goes into the submission, sorted."""
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and not is_excluded(p.relative_to(root).as_posix()))


def overleaf_files(report: Path) -> list[Path]:
    files = sorted({f for pattern in OVERLEAF for f in report.glob(pattern)})
    missing = [p for p in OVERLEAF if "*" not in p and not (report / p).exists()]
    if missing:
        raise FileNotFoundError(f"report files missing: {missing}")
    return files


def write_zip(path: Path, files: list[Path], base: Path) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(base).as_posix())


def check(zip_path: Path) -> None:
    """Unpack into a temporary folder and run the tests there."""
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(zip_path).extractall(tmp)
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                                cwd=tmp)
    if result.returncode:
        raise SystemExit("tests failed in the unpacked submission")
    print("tests pass in the unpacked submission")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="unpack and run the tests")
    args = ap.parse_args()

    report = ROOT / "report"
    if not list(report.glob("*.pdf")):
        raise SystemExit("no PDF in report/; build the report first")
    write_zip(ROOT / OVERLEAF_NAME, overleaf_files(report), report)

    files = submission_files() + [ROOT / OVERLEAF_NAME]
    out = ROOT / OUT_NAME
    write_zip(out, files, ROOT)
    size = sum(f.stat().st_size for f in files)
    print(f"wrote {out.name}: {len(files)} files, {size / 1e6:.1f} MB before compression, "
          f"{out.stat().st_size / 1e6:.1f} MB zipped")
    if args.check:
        check(out)


if __name__ == "__main__":
    main()
