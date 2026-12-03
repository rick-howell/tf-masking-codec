"""Build the listening-notes dashboard: outputs/notes.html.

Usage:  python notes.py [--excerpts speech harpsichord castanets]
                        [--rates 64 96 128]

Run after run_all.py. One card per excerpt and rate, with:
  * players for the original, baseline and improved files (played straight
    from prepared/ and outputs/decoded/, nothing is copied), one shared
    position, switch with buttons or O / 1 / 2 keys;
  * actual rates, sizes, compression ratios and key measurements;
  * "listen here" times, worked out from the measurements:
      - onsets where the two versions' pre-echo (above 1.5 kHz) differs most;
      - passages where the improved version adds the most noise, judged by
        the baseline PAM's threshold (where a quality loss would show);
      - passages where the baseline is worst, judged by the improved PAM's
        threshold (where the improvement should show);
  * notes for each version and a verdict.

Notes are saved in the browser, keyed by excerpt and rate, so they survive
rebuilding the page. Export them as Markdown (for the report) or JSON
(backup; can be loaded back).
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from evaluation.metrics import ENV_BLOCK, condition, reference, summarize
from evaluation.paths import find

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXCERPTS = ["speech", "harpsichord", "castanets"]
HOP_S = 1024 / 48000


def spaced_top(times_scores, n=3, min_gap=0.5):
    """Highest-scoring times, at least min_gap seconds apart."""
    out = []
    for t, s in sorted(times_scores, key=lambda ts: -ts[1]):
        if all(abs(t - u) >= min_gap for u, _ in out):
            out.append((t, s))
        if len(out) == n:
            break
    return sorted(out)


def hints(ref, base, impr):
    live = ref.live
    h = []
    # pre-echo differences at onsets
    if len(base.pre_echo_db):
        offset = len(ref.onsets) - len(base.pre_echo_db)
        times = ref.onsets[offset:] * ENV_BLOCK / 48000
        diff = impr.pre_echo_db - base.pre_echo_db
        top = spaced_top(list(zip(times, np.abs(diff))), 3, 0.3)
        h.append(dict(kind="Pre-echo differs most (onsets)",
                      items=[dict(t=round(float(t) - 0.15, 3), label=f"{t:.2f} s",
                                  detail=f"improved {'less' if d < 0 else 'more'} by {abs(d):.1f} dB")
                             for t, _ in top for d in [float(diff[np.argmin(np.abs(times - t))])]]))

    def frame_mean(nmr):
        return 10 * np.log10(np.mean(10 ** (nmr / 10), axis=1))
    k_times = np.arange(ref.X.shape[0]) * HOP_S
    extra = frame_mean(impr.nmr_db["baseline"]) - frame_mean(base.nmr_db["baseline"])
    top = spaced_top([(t, e) for t, e, l in zip(k_times, extra, live) if l], 3)
    h.append(dict(kind="Improved adds most noise (baseline's threshold)",
                  items=[dict(t=round(max(0.0, t - 0.5), 3), label=f"{t:.2f} s", detail=f"+{e:.1f} dB")
                         for t, e in top]))
    worst = frame_mean(base.nmr_db["improved"])
    top = spaced_top([(t, w) for t, w, l in zip(k_times, worst, live) if l], 3)
    h.append(dict(kind="Baseline worst (improved's threshold)",
                  items=[dict(t=round(max(0.0, t - 0.5), 3), label=f"{t:.2f} s", detail=f"NMR {w:+.1f} dB")
                         for t, w in top]))
    return h


FONTS = [("CM Serif", "normal", 400, "cm-main-regular.woff2"),
         ("CM Serif", "italic", 400, "cm-main-italic.woff2"),
         ("CM Serif", "normal", 700, "cm-main-bold.woff2"),
         ("CM Mono", "normal", 400, "cm-mono.woff2")]


def font_faces() -> str:
    """Computer Modern (from KaTeX, MIT licence) embedded as data URLs.

    Pages opened from disk cannot load font files beside them (browsers
    block file:// font requests), so the fonts travel inside the page.
    """
    rules = []
    for family, style, weight, fname in FONTS:
        b64 = base64.b64encode((ROOT / "evaluation" / "fonts" / fname).read_bytes()).decode("ascii")
        rules.append(f'@font-face{{font-family:"{family}";font-style:{style};font-weight:{weight};'
                     f'font-display:block;src:url(data:font/woff2;base64,{b64}) format("woff2")}}')
    return "\n".join(rules)


def storage_id(cards: list[dict]) -> str:
    """Key for the notes saved in the browser: changes whenever the set of
    compared files changes (the file names carry model and actual rate), so
    notes from an earlier set of encodings are never shown for a new one."""
    names = sorted(v["file"] for c in cards for v in c["versions"].values())
    return hashlib.sha1("\n".join(names).encode()).hexdigest()[:12]


def build(excerpts, rates) -> Path:
    cards = []
    for name in excerpts:
        conds = {(p, r): find(name, p, r, OUT) for p in ("baseline", "improved") for r in rates}
        if not any(conds.values()):
            print(f"{name}: no outputs, skipped")
            continue
        _, pcm = wavfile.read(ROOT / "prepared" / f"{name}_48k_mono.wav")
        ref = reference(name, pcm.astype(np.float64) / 32768.0)
        for rate in rates:
            if not (conds[("baseline", rate)] and conds[("improved", rate)]):
                continue
            card = dict(id=f"{name}-{rate}", excerpt=name, rate=rate,
                        original=f"../prepared/{name}_48k_mono.wav", versions={})
            cs = {}
            for pam in ("baseline", "improved"):
                pac, wav = conds[(pam, rate)]
                c = condition(ref, pac, wav, pam, rate)
                cs[pam] = c
                row = summarize(ref, c)
                card["versions"][pam] = dict(
                    file=f"decoded/{wav.name}", pac=pac.name,
                    actualKbps=row["actual_kbps"], bytes=row["file_bytes"],
                    ratio=round(16 * len(ref.x) / (8 * row["file_bytes"]), 2),
                    nmrBase=row["nmr_mean_db_vs_baseline"], nmrImpr=row["nmr_mean_db_vs_improved"],
                    overBase=row["bands_over_mask_pct_vs_baseline"],
                    overImpr=row["bands_over_mask_pct_vs_improved"],
                    preEcho=row["pre_echo_median_db"])
            card["hints"] = hints(ref, cs["baseline"], cs["improved"])
            cards.append(card)
            print(f"{name:12s} {rate:4d}k  card built")
    if not cards:
        raise SystemExit("nothing to build; run run_all.py first")
    template = (ROOT / "evaluation" / "notes_template.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", json.dumps(dict(cards=cards, storageId=storage_id(cards)), separators=(",", ":")))
    html = html.replace("/*__FONTS__*/", font_faces())
    out = OUT / "notes.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--excerpts", nargs="+", default=EXCERPTS, choices=EXCERPTS)
    ap.add_argument("--rates", nargs="+", type=int, default=[64, 96, 128])
    args = ap.parse_args()
    build(args.excerpts, args.rates)


if __name__ == "__main__":
    main()
