"""Figures for the report (after run_all.py; the block diagram is
report/make_diagram.py).

Usage (from the project folder):
    python report/make_figures.py

fig_masking.png   speech frame 27 (first onset): spectrum, baseline and
                  improved masking curves, band allowances
fig_surface.png   the time-frequency surface around the same frame
fig_fit.png       the kernel fitted to the author's masking curves
fig_render.png    3-D render of one masker's surface (codec / fitted skirts)
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fit_masking_curves                                  # noqa: E402
import plot_masking_compare                                # noqa: E402
import plot_masking_surface                                # noqa: E402
import plot_surface_render                                 # noqa: E402
from calibration.masking_fit import fit                    # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
FRAME = ("speech", 0.576)                                  # first onset after silence


def main() -> None:
    OUT.mkdir(exist_ok=True)
    note = "first onset after silence: the surface lowers the threshold before the attack"
    shutil.copy(plot_masking_compare.plot(*FRAME, note), OUT / "fig_masking.png")
    shutil.copy(plot_masking_surface.plot(*FRAME), OUT / "fig_surface.png")
    shutil.copy(plot_surface_render.main(), OUT / "fig_render.png")
    data = fit_masking_curves.load(fit_masking_curves.DEFAULT_CSV)
    fit_masking_curves.plot(data, fit(data), fit(data, free=("O",)), OUT / "fig_fit.png")
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("fig_*.png"))))


if __name__ == "__main__":
    main()
