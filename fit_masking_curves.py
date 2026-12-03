"""Calibrate the masking kernel to the author's own masking curves.

Usage:  python fit_masking_curves.py [data/masking_summary.csv]

Fits the kernel's lower slope a, upper slope b, corner w and offset O to the
masked thresholds measured in the masking-curves lab, and compares it with
the baseline's Schroeder spreading (a, b, w fixed at 25, 10, 1; only O
fitted). Both are also tested leaving one masker out at a time.

Writes outputs/masking_fit.md and figures/masking_fit.png. The fit only
calibrates the model to one listener; the codec comparison does not use it.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from calibration.masking_fit import (PARAMS, MaskingData, fit,
                                     leave_one_masker_out, predict)

ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "data" / "masking_summary.csv"
C_DATA, C_BASE, C_FIT, TEXT_2 = "#3d3d3a", "#eb6834", "#2a78d6", "#52514e"


def load(path: Path) -> MaskingData:
    """Masked-threshold rows of the lab's summary CSV (quiet rows skipped)."""
    with open(path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["masker_type"] == "noise"]
    if not rows:
        raise ValueError(f"{path}: no masked-threshold rows")
    col = lambda k: np.array([float(r[k]) for r in rows])
    return MaskingData(masker_hz=col("masker_hz"), probe_hz=col("probe_hz"),
                       masker_db=col("masker_dbfs"), bandwidth=col("noise_bw_pct") / 100,
                       threshold_db=col("masked_threshold_dbfs"),
                       quiet_db=col("quiet_threshold_dbfs"), sd_db=col("sd_db"))


def report(full, base, loo_full, loo_base, n) -> str:
    rows = [f"| {p} | {full.theta[p]:.1f} ± {full.se[p]:.1f} | "
            + (f"{base.theta[p]:.1f} (fixed)" if p != "O" else f"{base.theta[p]:.1f} ± {base.se['O']:.1f}")
            + " |" for p in PARAMS]
    loo = [f"| {int(f)} Hz | {loo_base[f]:.1f} | {loo_full[f]:.1f} |" for f in sorted(loo_full)]
    return "\n".join([
        "# Kernel fitted to the author's masking curves", "",
        f"{n} masked thresholds (4 noise maskers, 10 % bandwidth, -40 dBFS). "
        "Least squares with the kernel's exact Jacobian. ± is one standard error.", "",
        "| Parameter | Fitted (a, b, w, O free) | Baseline (Schroeder) |", "|---|---|---|", *rows,
        f"| RMS residual (dB) | {full.rms_db:.1f} | {base.rms_db:.1f} |", "",
        "a, b: lower and upper slope (dB/Bark); w: corner (Bark); O: threshold below the masker level (dB).", "",
        "## Leave one masker out (RMS prediction error, dB)", "",
        "| Held-out masker | Baseline (O fitted on the other three) | Fitted kernel |", "|---|---|---|", *loo,
        f"| Mean | {np.mean(list(loo_base.values())):.1f} | {np.mean(list(loo_full.values())):.1f} |", ""])


def plot(data, full, base, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), dpi=150, sharey=True)
    for ax, f in zip(axes, np.unique(data.masker_hz)):
        sel = data.masker_hz == f
        d = data.subset(sel)
        probe = np.geomspace(0.45 * f, 2.2 * f, 300)
        grid = MaskingData(masker_hz=np.full_like(probe, f), probe_hz=probe,
                           masker_db=np.full_like(probe, d.masker_db[0]),
                           bandwidth=np.full_like(probe, d.bandwidth[0]),
                           threshold_db=np.zeros_like(probe),
                           quiet_db=np.interp(np.log(probe), np.log(d.probe_hz), d.quiet_db),
                           sd_db=np.zeros_like(probe))
        ax.plot(probe, predict(base.theta, grid)[0], color=C_BASE, lw=1.8, label="Baseline (Schroeder)")
        ax.plot(probe, predict(full.theta, grid)[0], color=C_FIT, lw=1.8, ls=(0, (5, 2)), label="Fitted kernel")
        ax.plot(probe, grid.quiet_db, color=TEXT_2, lw=0.9, ls=":", label="Threshold in quiet")
        ax.errorbar(d.probe_hz, d.threshold_db, yerr=d.sd_db, fmt="o", ms=4, color=C_DATA,
                    capsize=2, lw=0.8, label="Measured")
        ax.set_xscale("log")
        ticks = [t for t in (250, 500, 1000, 2000, 4000, 8000) if 0.45 * f <= t <= 2.2 * f]
        ax.set_xticks(ticks, [f"{t / 1000:g}k" if t >= 1000 else str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{int(f)} Hz noise masker", fontsize=10, loc="left")
        ax.set_xlabel("Probe frequency (Hz)")
        ax.grid(True, color="#e4e3df", lw=0.6)
    axes[0].set_ylabel("Masked threshold (dBFS)")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    data = load(path)
    full = fit(data)
    base = fit(data, free=("O",))
    loo_full = leave_one_masker_out(data)
    loo_base = leave_one_masker_out(data, free=("O",))
    text = report(full, base, loo_full, loo_base, len(data))
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "masking_fit.md").write_text(text, encoding="utf-8")
    plot(data, full, base, ROOT / "figures" / "masking_fit.png")
    print(text)


if __name__ == "__main__":
    main()
