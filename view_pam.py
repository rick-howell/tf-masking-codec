"""Build the PAM viewer: outputs/pam_view.html.

Usage:  python view_pam.py [--excerpts speech harpsichord castanets]

A single offline page that shows what the improved PAM does, frame by frame:
where in each excerpt it acts, the baseline and improved masking curves of
the selected frame, the time-frequency surface around it, the bits each
version spent, and the decoded audio. Run after run_all.py (and
run_all.py --final for castanets).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from codec.mdct import mdct
from evaluation.page_fonts import font_faces
from evaluation.pam_view import excerpt_data, page_data
from evaluation.paths import find

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXCERPTS = ["speech", "harpsichord", "castanets"]
RATES = [64, 96, 128]
PAMS = ["baseline", "improved"]


def condition_files(name: str) -> dict:
    """{rate: {pam: (pac, wav relative to outputs/, actual kb/s)}} for rates
    where both PAMs were encoded."""
    out = {}
    for rate in RATES:
        found = {p: find(name, p, rate, OUT) for p in PAMS}
        if all(found.values()):
            out[rate] = {p: (pac, f"decoded/{wav.name}", float(wav.stem.rsplit("_", 1)[1][:-4]))
                         for p, (pac, wav) in found.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--excerpts", nargs="+", default=EXCERPTS, choices=EXCERPTS)
    args = ap.parse_args()
    excerpts = {}
    for name in args.excerpts:
        files = condition_files(name)
        if not files:
            print(f"{name}: no encoded files, skipped")
            continue
        _, pcm = wavfile.read(ROOT / "prepared" / f"{name}_48k_mono.wav")
        x = pcm.astype(np.float64) / 32768.0
        excerpts[name] = excerpt_data(name, x, mdct(x), files)
        excerpts[name]["original"] = f"../prepared/{name}_48k_mono.wav"
        print(f"{name}: {len(files)} rates")
    if not excerpts:
        raise SystemExit("nothing to show; run run_all.py first")
    template = (ROOT / "evaluation" / "pam_view_template.html").read_text(encoding="utf-8")
    html = (template.replace("/*__FONTS__*/", font_faces())
                    .replace("/*__DATA__*/null", json.dumps(page_data(excerpts), separators=(",", ":"))))
    out = OUT / "pam_view.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
