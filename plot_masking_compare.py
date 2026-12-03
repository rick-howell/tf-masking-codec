"""Baseline vs improved masking curves for one frame (the required figure).

Usage:  python plot_masking_compare.py                    # the report frames
        python plot_masking_compare.py speech 8.149       # any excerpt / time

Output: figures/masking_compare_<excerpt>_<time>s.png

Top panel: input spectrum (2048-point Hann FFT, per bin), the baseline and
the improved global masking curves (simultaneous masking + threshold in
quiet), and the threshold in quiet.

Bottom panel: the band noise allowances the quantizer actually uses, per
MDCT line. The time-frequency surface itself, around the same frame, is
drawn by plot_masking_surface.py.

Frame k is centred at t = k * 1024 / 48000 s (2048-sample window). All levels
are dB SPL with a full-scale sine = 96 dB SPL. Castanets is the held-out
excerpt: plot it only after the improved PAM is frozen.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from codec import FS, HOP
from codec.bands import SFB_OFFSETS_48K, band_edges_hz
from codec.mdct import M, mdct
from codec.psychoacoustic import analyze as baseline_analyze
from codec.psychoacoustic import fft_freqs, power_to_db_spl
from codec.psychoacoustic_improved import analyze as improved_analyze

ROOT = Path(__file__).resolve().parent
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_SPEC, C_BASE, C_IMPR = "#9c9a92", "#eb6834", "#2a78d6"
WIDTHS = np.diff(SFB_OFFSETS_48K)

# Report frames: tuning excerpts only (castanets is held out).
REPORT_FRAMES = [          # (excerpt, time in s, note)
    ("speech", 0.576, "first onset after silence: the surface lowers the threshold before the attack"),
    ("speech", 6.485, "onset after a pause inside the sentence"),
    ("harpsichord", 2.0, "steady passage (control): the two curves coincide"),
]


def per_line_db(allowed_row):
    return power_to_db_spl(allowed_row / WIDTHS / M)


def plot(name: str, time_s: float, note: str = "") -> Path:
    _, data = wavfile.read(ROOT / "prepared" / f"{name}_48k_mono.wav")
    x = data.astype(np.float64) / 32768.0
    X = mdct(x)
    base = baseline_analyze(x, X)
    impr = improved_analyze(x, X)
    k = int(round(time_s * FS / HOP))
    t_c = k * HOP / FS

    f = fft_freqs()[1:]
    edges = band_edges_hz().astype(float)
    edges[0] = f[0]                                  # log axis cannot show 0 Hz
    band_in = power_to_db_spl(np.add.reduceat(X[k] ** 2, SFB_OFFSETS_48K[:-1]) / WIDTHS / M)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.6), dpi=150, sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]}, facecolor=SURFACE)
    # --- top: per-bin curves
    ax1.plot(f, base.spectrum_db[k, 1:], color=C_SPEC, lw=0.9, label="Input spectrum (per FFT bin)")
    ax1.plot(f, base.global_db[k, 1:], color=C_BASE, lw=2.0, label="Baseline masking curve")
    ax1.plot(f, impr.global_db[k, 1:], color=C_IMPR, lw=2.0, ls=(0, (5, 2)), label="Improved: lowest point of the time-frequency surface\nwhere the frame's noise lands")
    ax1.plot(f, base.ath_db[1:], color=TEXT_2, lw=1.1, ls=(0, (4, 3)), label="Threshold in quiet")
    ax1.set_ylabel("Level (dB SPL)", color=TEXT)
    ax1.set_title(f"{name.capitalize()}: frame {k}, centred at t = {t_c:.3f} s "
                  f"(2048-sample Hann window, {2048 / FS * 1000:.1f} ms)"
                  + (f"\n{note}" if note else ""), color=TEXT, loc="left", fontsize=11)
    # --- bottom: band allowances used by the quantizer
    ax2.stairs(band_in, edges, baseline=-20, fill=True, color=C_SPEC, alpha=0.3,
               label="Input band level (per line)")
    ax2.stairs(per_line_db(base.allowed_noise[k]), edges, baseline=None, color=C_BASE, lw=2.0,
               label="Baseline allowance")
    ax2.stairs(per_line_db(impr.allowed_noise[k]), edges, baseline=None, color=C_IMPR, lw=2.0,
               ls=(0, (5, 2)), label="Improved allowance")
    ax2.set_ylabel("Noise allowance\n(dB SPL per MDCT line)", color=TEXT)
    ax2.set_xlabel("Frequency (Hz)", color=TEXT)

    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.set_xscale("log")
        ax.set_xlim(20, 24000)
        ax.set_ylim(-20, 100)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TEXT_2)
        ax.tick_params(colors=TEXT_2)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                  fontsize=8.5, labelcolor=TEXT, borderaxespad=0)
    ax2.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax2.set_xticklabels(["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    fig.text(0.01, 0.005, "Calibration: a full-scale sine is 96 dB SPL. "
             "Spectrum and curves per 2048-point FFT bin; allowances per MDCT line "
             "(band allowance / band width / 1024).", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))

    out = ROOT / "figures" / f"masking_compare_{name}_{time_s:g}s.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        plot(args[0], float(args[1]) if len(args) > 1 else 2.0)
    else:
        for name, t, note in REPORT_FRAMES:
            plot(name, t, note)
