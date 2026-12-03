"""Blind ABX listening test: baseline vs improved PAM.

Build the test page (after run_all.py):
    python abx.py build [--excerpts speech harpsichord castanets]
                        [--rates 64 96 128] [--seconds 4] [--trials 16]
                        [--start speech=3.2 ...]
    -> outputs/abx.html   (open in a browser; works offline)

Score downloaded results:
    python abx.py score abx_results.json
    -> outputs/abx_results.md

Clip choice. For each comparison (excerpt, rate) one segment of --seconds is
used: the window where the two decoded versions differ most (largest energy
of baseline - improved, 50 ms steps). This is the usual "critical excerpt"
choice for detecting a difference. It looks only at how much the versions
differ, not at which is closer to the original, so it does not favour
either. --start overrides it with a fixed start time per excerpt. All three
versions (original, baseline, improved) are cut from the same samples and
get the same 10 ms fade in and out.

Each trial: A and B are the baseline and improved versions in random order
(hidden from the listener); X is A or B at random. The listener answers
whether X is A or B, then which of A and B sounded better, or no preference.
The ABX score is tested against chance with a one-sided binomial test;
preferences tell the direction.
"""

import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from evaluation.paths import find

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FS = 48_000
EXCERPTS = ["speech", "harpsichord", "castanets"]
FADE_S = 0.010
STEP_S = 0.050


# --------------------------------------------------------------------------
# Clips
# --------------------------------------------------------------------------
def read_pcm(path: Path) -> np.ndarray:
    fs, d = wavfile.read(path)
    assert fs == FS and d.ndim == 1
    return d.astype(np.float64) / 32768.0


def critical_window(a: np.ndarray, b: np.ndarray, seconds: float) -> int:
    """Start sample of the window where a and b differ most (energy)."""
    n, step = int(seconds * FS), int(STEP_S * FS)
    d2 = np.concatenate([[0.0], np.cumsum((a - b) ** 2)])
    starts = np.arange(0, len(a) - n + 1, step)
    if len(starts) == 0:
        return 0
    energy = d2[starts + n] - d2[starts]
    return int(starts[np.argmax(energy)])


def cut(x: np.ndarray, start: int, n: int) -> np.ndarray:
    y = x[start:start + n].copy()
    f = int(FADE_S * FS)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, f))
    y[:f] *= ramp
    y[-f:] *= ramp[::-1]
    return y


def wav_b64(y: np.ndarray) -> str:
    buf = io.BytesIO()
    wavfile.write(buf, FS, np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build(excerpts, rates, seconds, trials, starts=None,
          pams: tuple = ("baseline", "improved"), out_name: str = "abx.html") -> Path:
    starts = starts or {}
    comps = []
    for name in excerpts:
        orig = read_pcm(ROOT / "prepared" / f"{name}_48k_mono.wav")
        for rate in rates:
            found = {p: find(name, p, rate, OUT) for p in pams}
            files = {p: f[1] for p, f in found.items() if f}
            if len(files) < 2:
                print(f"{name} {rate}k: decoded files missing, skipped")
                continue
            dec = {p: read_pcm(f)[:len(orig)] for p, f in files.items()}
            if name in starts:
                start = int(round(starts[name] * FS))
            else:
                start = critical_window(dec[pams[0]], dec[pams[1]], seconds)
            n = int(seconds * FS)
            comps.append(dict(
                id=f"{name}-{rate}", excerpt=name, rate=rate,
                startS=round(start / FS, 3), seconds=seconds,
                audio={"original": wav_b64(cut(orig, start, n)),
                       **{p: wav_b64(cut(y, start, n)) for p, y in dec.items()}}))
            print(f"{name:12s} {rate:4d}k  segment {start / FS:6.2f}-{(start + n) / FS:6.2f} s")
    if not comps:
        raise SystemExit("nothing to build; run run_all.py first")
    data = dict(trials=trials, comparisons=comps, pams=list(pams))
    template = (ROOT / "evaluation" / "abx_template.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = OUT / out_name
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}  ({len(comps)} comparisons x {trials} trials)")
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def binom_p_at_least(k: int, n: int) -> float:
    """One-sided P(X >= k) for X ~ Binomial(n, 0.5)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def tally(results: dict) -> list[dict]:
    """Per comparison: excerpt, rate, correct k of n, one-sided p, and the
    blind preferences (improved, baseline, none). Unanswered trials are
    left out."""
    rows = []
    for cid, trials in results["results"].items():
        done = [t for t in trials if t.get("answer")]
        if not done:
            continue
        k = sum(t["answer"] == t["x"] for t in done)
        chosen = [t["a"] if t["prefer"] == "A" else t["b"]
                  for t in done if t.get("prefer") in ("A", "B")]
        pams = results.get("pams", ["baseline", "improved"])
        name, rate = cid.rsplit("-", 1)
        rows.append(dict(excerpt=name, rate=int(rate), k=k, n=len(done),
                         p=binom_p_at_least(k, len(done)),
                         pams=pams, prefer={p: chosen.count(p) for p in pams},
                         prefer_improved=chosen.count("improved"),
                         prefer_baseline=chosen.count("baseline"),
                         prefer_none=sum(t.get("prefer") == "none" for t in done)))
    return rows


def score(path: Path) -> Path:
    res = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = tally(res)
    pa, pb = rows[0]["pams"] if rows else ("baseline", "improved")
    lines = ["# ABX listening results", "",
             "One-sided binomial test against guessing (p = 0.5). "
             "\"Detected\" means p < 0.05. Preferences were given blind, "
             "after each X answer.", "",
             f"| Excerpt | Rate | Correct / trials | p | Detected | Prefer {pb} | Prefer {pa} | No preference |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['excerpt']} | {r['rate']} | {r['k']} / {r['n']} | {r['p']:.4f} | "
                     f"{'yes' if r['p'] < 0.05 else 'no'} | {r['prefer'][pb]} | "
                     f"{r['prefer'][pa]} | {r['prefer_none']} |")
    if res.get("notes"):
        lines += ["", "Listener notes:", "", res["notes"]]
    out = OUT / f"{Path(path).stem}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--excerpts", nargs="+", default=EXCERPTS, choices=EXCERPTS)
    b.add_argument("--rates", nargs="+", type=int, default=[64, 96, 128])
    b.add_argument("--seconds", type=float, default=4.0)
    b.add_argument("--trials", type=int, default=16)
    b.add_argument("--pams", nargs=2, default=["baseline", "improved"], metavar=("A", "B"),
                   help="the two PAMs to compare (default: baseline improved)")
    b.add_argument("--out", default="abx.html", help="page name in outputs/")
    b.add_argument("--start", nargs="+", default=[], metavar="EXCERPT=SECONDS",
                   help="use a fixed segment start instead of the most-different window, "
                        "e.g. --start speech=3.2 castanets=5")
    s = sub.add_parser("score")
    s.add_argument("results", type=Path)
    args = ap.parse_args()
    if args.cmd == "build":
        starts = {k: float(v) for k, v in (a.split("=", 1) for a in args.start)}
        build(args.excerpts, args.rates, args.seconds, args.trials, starts,
              tuple(args.pams), args.out)
    else:
        score(args.results)


if __name__ == "__main__":
    main()
