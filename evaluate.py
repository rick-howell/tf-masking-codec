"""Measure encoded outputs against common thresholds.

Usage:  python evaluate.py [--excerpts speech harpsichord] [--rates 64 96 128]
                           [--pams baseline improved ...]

Reads outputs/encoded/<excerpt>_<pam>_<rate>k_<actual>kbps.pac and the
matching outputs/decoded/*.wav (run run_all.py first) plus prepared/<excerpt>_48k_mono.wav.
Every condition is measured against BOTH the baseline and the improved PAM's
thresholds, computed from the input (see evaluation/metrics.py).

Writes
  outputs/evaluation.md   per-condition table + improved-vs-baseline pairs
  outputs/evaluation.csv  per-condition numbers
  outputs/evaluation_pairs.csv  improved-minus-baseline numbers

The page that shows what the improved PAM does is built by view_pam.py.

Rows are merged into the existing tables, so evaluating some conditions
keeps the numbers of the others.

By default only excerpts whose files exist are evaluated, so the held-out
castanets excerpt is left out until it has been encoded.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from evaluation.paths import find
from evaluation.tables import update_csv
from evaluation.metrics import (REF_PAMS, condition, reference,
                                summarize)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXCERPTS = ["speech", "harpsichord", "castanets"]


def paths(name, pam, rate):
    return find(name, pam, rate, OUT)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def paired(ref, base, impr) -> dict:
    d = dict(excerpt=base.excerpt, target_kbps=base.target_kbps,
             actual_kbps_baseline=round(base.actual_kbps, 3),
             actual_kbps_improved=round(impr.actual_kbps, 3))
    live = ref.live
    for r in REF_PAMS:
        b = 10 * np.log10(np.mean(10 ** (base.nmr_db[r][live] / 10)))
        i = 10 * np.log10(np.mean(10 ** (impr.nmr_db[r][live] / 10)))
        d[f"delta_nmr_db_vs_{r}"] = round(float(i - b), 2)
        d[f"over_mask_pct_vs_{r}"] = (f"{100 * np.mean(base.nmr_db[r][live] > 0):.2f}"
                                      f" -> {100 * np.mean(impr.nmr_db[r][live] > 0):.2f}")
    if len(base.pre_echo_db):
        diff = impr.pre_echo_db - base.pre_echo_db
        d["delta_pre_echo_median_db"] = round(float(np.median(diff)), 2)
        d["onsets_improved_pct"] = round(float(100 * np.mean(diff < 0)), 1)
        d["onsets"] = int(len(diff))
        full = impr.pre_echo_full_db - base.pre_echo_full_db
        d["delta_pre_echo_full_median_db"] = round(float(np.median(full)), 2)
    return d


def write_tables(rows, pairs):
    """Merge this run into evaluation.csv and evaluation_pairs.csv, then
    rewrite evaluation.md from everything measured so far."""
    rows = update_csv(OUT / "evaluation.csv", rows, ("excerpt", "pam", "target_kbps"))
    pairs = update_csv(OUT / "evaluation_pairs.csv", pairs, ("excerpt", "target_kbps"))

    def table(items, cols):
        lines = ["| " + " | ".join(h for _, h in cols) + " |",
                 "|" + "---|" * len(cols)]
        for it in items:
            lines.append("| " + " | ".join(
                "" if it.get(k) is None else str(it.get(k)) for k, _ in cols) + " |")
        return "\n".join(lines)

    per = [("excerpt", "Excerpt"), ("pam", "PAM"), ("target_kbps", "Target"),
           ("actual_kbps", "Actual kb/s"),
           ("nmr_mean_db_vs_baseline", "Mean NMR vs base (dB)"),
           ("bands_over_mask_pct_vs_baseline", "Bands > mask vs base (%)"),
           ("worst_frame_nmr_db_vs_baseline", "Worst frame vs base (dB)"),
           ("nmr_mean_db_vs_improved", "Mean NMR vs impr (dB)"),
           ("bands_over_mask_pct_vs_improved", "Bands > mask vs impr (%)"),
           ("worst_frame_nmr_db_vs_improved", "Worst frame vs impr (dB)"),
           ("pre_echo_median_db", "Pre-echo > 1.5 kHz (dB)"),
           ("pre_echo_full_median_db", "Pre-echo full band (dB)")]
    pc = [("excerpt", "Excerpt"), ("target_kbps", "Target"),
          ("actual_kbps_baseline", "Actual base"), ("actual_kbps_improved", "Actual impr"),
          ("delta_nmr_db_vs_baseline", "Δ mean NMR vs base (dB)"),
          ("over_mask_pct_vs_baseline", "Bands > mask vs base (%)"),
          ("delta_nmr_db_vs_improved", "Δ mean NMR vs impr (dB)"),
          ("over_mask_pct_vs_improved", "Bands > mask vs impr (%)"),
          ("delta_pre_echo_median_db", "Δ pre-echo > 1.5 kHz (dB)"),
          ("onsets_improved_pct", "Onsets with less pre-echo > 1.5 kHz (%)"),
          ("delta_pre_echo_full_median_db", "Δ pre-echo full band (dB)")]
    text = f"""# Evaluation

Every condition is measured against both PAMs' thresholds, computed from the
input. NMR = measured quantization-noise energy minus the threshold, per band
and frame (dB); negative is below the mask. "Mean NMR" averages the linear
ratio over all bands of all non-silent frames. "Worst frame" is the highest
frame-average NMR. Pre-echo = error energy vs input energy in the 40-5 ms
before each detected onset (dB, median over onsets; lower is better),
measured above 1.5 kHz (main figure: the ear resolves timing poorly at low
frequencies) and over the full band. Deltas are medians of per-onset differences. See
evaluation/metrics.py.

## Per condition

{table(rows, per)}
"""
    if pairs:
        text += f"""
## Improved minus baseline (same excerpt, same target rate)

Negative deltas favour the improved PAM. "Bands > mask" shows baseline -> improved.

{table(pairs, pc)}
"""
    (OUT / "evaluation.md").write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--excerpts", nargs="+", default=EXCERPTS, choices=EXCERPTS)
    ap.add_argument("--rates", nargs="+", type=int, default=[64, 96, 128])
    ap.add_argument("--pams", nargs="+", default=["baseline", "improved"])
    args = ap.parse_args()

    rows, pairs = [], []
    for name in args.excerpts:
        have = [(p, r) for p in args.pams for r in args.rates
                if paths(name, p, r) is not None]
        if not have:
            print(f"{name}: no encoded files, skipped")
            continue
        _, pcm = wavfile.read(ROOT / "prepared" / f"{name}_48k_mono.wav")
        ref = reference(name, pcm.astype(np.float64) / 32768.0)
        by_key = {}
        for pam, rate in have:
            c = condition(ref, *paths(name, pam, rate), pam, rate)
            by_key[(pam, rate)] = c
            rows.append(summarize(ref, c))
            print(f"{name:12s} {pam:9s} {rate:4d}k  NMR vs base {rows[-1]['nmr_mean_db_vs_baseline']:6.2f} dB, "
                  f"vs impr {rows[-1]['nmr_mean_db_vs_improved']:6.2f} dB, "
                  f"pre-echo >1.5k {rows[-1]['pre_echo_median_db']} dB, "
                  f"full {rows[-1]['pre_echo_full_median_db']} dB")
        for rate in args.rates:
            if ("baseline", rate) in by_key and ("improved", rate) in by_key:
                pairs.append(paired(ref, by_key[("baseline", rate)],
                                    by_key[("improved", rate)]))
    if not rows:
        raise SystemExit("nothing to evaluate; run run_all.py first")
    write_tables(rows, pairs)
    print(f"wrote {OUT / 'evaluation.md'}")


if __name__ == "__main__":
    main()
