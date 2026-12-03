"""LaTeX table bodies for the report, computed from the output files.

Usage (from the project folder, after run_all.py --final, evaluate.py,
abx.py score and fit_masking_curves.py):
    python report/make_tables.py

tables/results.tex   every excerpt x rate x PAM: actual rate, size, ratio,
                     unusable bits, NMR against both thresholds, bands above
                     the baseline's mask, pre-echo, clipped samples
tables/abx.tex       blind ABX results, baseline vs improved (abx_results*.json)
tables/fit.tex       kernel fitted to the masking-curves lab vs Schroeder
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abx import tally                                  # noqa: E402
from calibration.masking_fit import PARAMS, fit, leave_one_masker_out   # noqa: E402
from evaluation.tables import read_rows                # noqa: E402
from fit_masking_curves import DEFAULT_CSV, load       # noqa: E402

OUT = Path(__file__).resolve().parent / "tables"
EXCERPTS = ["speech", "harpsichord", "castanets"]
NAMES = {"speech": "Speech", "harpsichord": "Harpsichord", "castanets": "Castanets$^\\dagger$"}


def num(v, d=1) -> str:
    v = float(v)
    return ("$-$" if v < 0 else "") + f"{abs(v):.{d}f}"


def results_rows() -> list[str]:
    runs = {(r["excerpt"], r["pam"], int(r["target_kbps"])): r
            for r in read_rows(ROOT / "outputs" / "results.csv")}
    ev = {(r["excerpt"], r["pam"], int(r["target_kbps"])): r
          for r in read_rows(ROOT / "outputs" / "evaluation.csv")}
    rows = []
    for name in EXCERPTS:
        for rate in (64, 96, 128):
            for pam in ("baseline", "improved"):
                r, e = runs[(name, pam, rate)], ev[(name, pam, rate)]
                first = pam == "baseline"
                rows.append(
                    f"{NAMES[name] if first and rate == 64 else ''} & {rate if first else ''} & "
                    f"{pam.capitalize()} & {float(r['actual_kbps']):.3f} & {int(r['file_bytes']):,} & "
                    f"{float(r['compression_ratio']):.2f} & {int(r['overflow_bits']) / 1000:.1f} & "
                    f"{num(e['nmr_mean_db_vs_baseline'])} & {num(e['nmr_mean_db_vs_improved'])} & "
                    f"{float(e['bands_over_mask_pct_vs_baseline']):.1f} & "
                    f"{num(e['pre_echo_median_db'])} & {r['clipped']} \\\\")
            if rate == 128 and name != EXCERPTS[-1]:
                rows[-1] += r" \colrule"
    return rows


def fmt_p(p: float) -> str:
    """Binomial p for the table: three decimals, '$<$0.001' below that."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def abx_rows() -> list[str]:
    rows = []
    for path in sorted(ROOT.glob("abx_results*.json")):
        for r in tally(json.loads(path.read_text(encoding="utf-8"))):
            if list(r["pams"]) != ["baseline", "improved"]:
                continue                       # side experiments are reported in the text
            rows.append(f"{r['excerpt'].capitalize()} & {r['rate']} & {r['k']}/{r['n']} & "
                        f"{fmt_p(r['p'])} & {r['prefer_improved']} & {r['prefer_baseline']} & "
                        f"{r['prefer_none']} \\\\")
    return rows


def fit_rows() -> list[str]:
    data = load(DEFAULT_CSV)
    full, base = fit(data), fit(data, free=("O",))
    loo_f, loo_b = leave_one_masker_out(data), leave_one_masker_out(data, free=("O",))
    mean = lambda d: sum(d.values()) / len(d)
    names = {"a": "Lower slope $a$ (dB/Bark)", "b": "Upper slope $b$ (dB/Bark)",
             "w": "Corner $w$ (Bark)", "O": "Offset $O$ (dB)"}
    dec = {"a": 1, "b": 1, "w": 2, "O": 1}
    rows = [f"{names[p]} & {full.theta[p]:.{dec[p]}f} $\\pm$ {full.se[p]:.{dec[p]}f} & "
            + (f"{base.theta[p]:.1f} $\\pm$ {base.se[p]:.1f}" if p == "O" else f"{base.theta[p]:.0f} (fixed)")
            + " \\\\" for p in PARAMS]
    rows.append(f"RMS error, all points (dB) & {full.rms_db:.1f} & {base.rms_db:.1f} \\\\")
    rows.append(f"RMS error, masker left out (dB) & {mean(loo_f):.1f} & {mean(loo_b):.1f} \\\\")
    return rows


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, rows in (("results", results_rows()), ("abx", abx_rows()), ("fit", fit_rows())):
        (OUT / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"wrote {OUT / name}.tex ({len(rows)} rows)")


if __name__ == "__main__":
    main()
