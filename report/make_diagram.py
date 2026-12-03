"""Block diagram of the two psychoacoustic models (needs no audio data).

Usage (from the project folder):
    python report/make_diagram.py

fig_pam.png   baseline stages (solid orange boxes) and the time axis the
              improved PAM adds (dashed blue boxes), 170 mm wide
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
C_BASE, C_IMPR, C_INK = "#d0602a", "#1f5fa8", "#333333"
F_BASE, F_IMPR = "#fbf1ec", "#edf2f9"
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "savefig.dpi": 300,
})

W_FIG, H_FIG = 170, 66          # mm
BOX_W, GAP = 24, 4              # baseline row
TOP_Y, TOP_H = 34, 20           # baseline row: bottom edge and height
LOW_Y, LOW_H = 5, 17            # improved row

BASELINE = [
    ("Spectrum", "2048-sample\nHann FFT; full-\nscale sine reads\n96 dB SPL"),
    ("Masker offset", "every bin is\nlowered by\n$O_\\mathrm{T}(z)$"),
    ("Spreading", "each masker is\nspread along\nthe Bark scale"),
    ("Global curve", "maskers summed,\nthreshold in\nquiet added"),
    ("Band allowance", "$A_b = W_b \\times$\nminimum of the\ncurve in band $b$"),
    ("Quantizer", "scale factor\n$\\mathit{sf}_b$ from $A_b$\n(Eq. 2)"),
]
IMPROVED = {  # name: (width in mm, title, text)
    "envelope": (30, "Temporal envelope",
                 "256-point FFT per 5.33-ms\nsub-block; maskers $P(j,s)$\nper sub-block"),
    "time": (27, "Spreading in time",
             "kernel $K$ along $t$;\nsoft maximum\n($\\alpha_t = 8$)"),
    "frame": (27, "Frame threshold",
              "minimum of $T/\\hat v_s$\nwhere the frame's\nnoise lands"),
}


def box(ax, x, y, w, h, title, text, edge, fill, dashed=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=0.9,
                           ls=(0, (3, 1.6)) if dashed else "-"))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", weight="bold",
            color=C_INK, fontsize=7.2)
    ax.text(x + w / 2, y + h - 6.3, text, ha="center", va="top", color=C_INK,
            fontsize=6.6, linespacing=1.15)


def arrow(ax, pts, color=C_INK, dashed=False):
    """Polyline arrow through pts (mm); the head is on the last segment."""
    ls = (0, (3, 1.6)) if dashed else "-"
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=0.8, ls=ls,
                solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7,
                                 color=color, lw=0.8, ls=ls, shrinkA=0, shrinkB=0))


def fig_pam():
    fig = plt.figure(figsize=(W_FIG * MM, H_FIG * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_FIG)
    ax.set_ylim(0, H_FIG)
    ax.axis("off")

    x0 = (W_FIG - (len(BASELINE) * BOX_W + (len(BASELINE) - 1) * GAP)) / 2
    lefts = [x0 + k * (BOX_W + GAP) for k in range(len(BASELINE))]
    centers = [l + BOX_W / 2 for l in lefts]
    mid_top = TOP_Y + TOP_H / 2
    for (title, text), l in zip(BASELINE, lefts):
        box(ax, l, TOP_Y, BOX_W, TOP_H, title, text, C_BASE, F_BASE)
    for k in range(len(BASELINE) - 1):
        arrow(ax, [(lefts[k] + BOX_W, mid_top), (lefts[k + 1], mid_top)])

    # improved stages: the envelope turns each frame spectrum into maskers per
    # sub-block, which go through the baseline's spreading; the result is
    # spread in time and turned into one threshold per frame
    low_mid, low_top = LOW_Y + LOW_H / 2, LOW_Y + LOW_H
    xs = {"envelope": (centers[0] + centers[1]) / 2 - IMPROVED["envelope"][0] / 2,
          "time": centers[3] - IMPROVED["time"][0] / 2,
          "frame": centers[4] + 3 - IMPROVED["frame"][0] / 2}
    for key, (w, title, text) in IMPROVED.items():
        box(ax, xs[key], LOW_Y, w, LOW_H, title, text, C_IMPR, F_IMPR, dashed=True)
    env_right = xs["envelope"] + IMPROVED["envelope"][0]
    arrow(ax, [(centers[0], TOP_Y), (centers[0], low_top)], C_IMPR, True)
    arrow(ax, [(env_right, low_mid), (centers[2] - 3, low_mid), (centers[2] - 3, TOP_Y)], C_IMPR, True)
    arrow(ax, [(centers[2] + 3, TOP_Y), (centers[2] + 3, low_mid), (xs["time"], low_mid)], C_IMPR, True)
    arrow(ax, [(xs["time"] + IMPROVED["time"][0], low_mid), (xs["frame"], low_mid)], C_IMPR, True)
    arrow(ax, [(centers[4] + 3, low_top), (centers[4] + 3, TOP_Y)], C_IMPR, True)

    # key, above the baseline row
    kx, ky = lefts[0], TOP_Y + TOP_H + 5
    for label, edge, fill, dashed in (("Baseline stage", C_BASE, F_BASE, False),
                                      ("Added in the improved PAM (the time axis)", C_IMPR, F_IMPR, True)):
        ax.add_patch(Rectangle((kx, ky), 6, 3.6, facecolor=fill, edgecolor=edge, lw=0.9,
                               ls=(0, (3, 1.6)) if dashed else "-"))
        t = ax.text(kx + 8, ky + 1.8, label, va="center", color=C_INK, fontsize=7)
        kx += 8 + len(label) * 1.35 + 8
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig_pam.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_pam()
    print("wrote", OUT / "fig_pam.png")
