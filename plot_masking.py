"""Plot the input spectrum and baseline global masking curve for one frame.

Usage:  python plot_masking.py [excerpt] [time_s]
        e.g. python plot_masking.py harpsichord 2.0
Output: figures/masking_<excerpt>_<time>s.png

Frame k covers padded samples [k*1024, k*1024 + 2048); with the 1024-sample
front pad its centre lies at original sample k*1024, i.e. time k*1024/48000 s.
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
from codec.mdct import M
from codec.psychoacoustic import analyze, fft_freqs, power_to_db_spl

ROOT = Path(__file__).resolve().parent

# Reference palette (light mode), categorical slots 1-3 plus neutral ink.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
C_SPEC, C_GLOBAL, C_BAND = "#2a78d6", "#eb6834", "#1baf7a"


def main(name: str = "harpsichord", time_s: float = 2.0) -> Path:
    fs, data = wavfile.read(ROOT / "prepared" / f"{name}_48k_mono.wav")
    x = data.astype(np.float64) / 32768.0
    res = analyze(x)
    k = int(round(time_s * FS / HOP))
    t_centre = k * HOP / FS

    f = fft_freqs()[1:]
    spec, glob, ath = res.spectrum_db[k, 1:], res.global_db[k, 1:], res.ath_db[1:]
    # band allowance as per-line level, drawn as steps over each band
    per_line = res.allowed_noise[k] / np.diff(SFB_OFFSETS_48K) / M
    band_db = power_to_db_spl(per_line)
    edges = band_edges_hz()
    edges[0] = f[0]                      # log axis cannot show 0 Hz

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(f, spec, color=C_SPEC, lw=1.0, label="Input spectrum (Hann FFT, per bin)")
    ax.plot(f, glob, color=C_GLOBAL, lw=2.0, label="Baseline global masking curve")
    ax.stairs(band_db, edges, baseline=None, color=C_BAND, lw=2.0,
              label="Band noise allowance (per line, band minimum)")
    ax.plot(f, ath, color=TEXT_2, lw=1.2, ls=(0, (4, 3)), label="Threshold in quiet")

    ax.set_xscale("log")
    ax.set_xlim(20, 24000)
    ax.set_ylim(-20, 100)
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax.set_xticklabels(["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.set_xlabel("Frequency (Hz)", color=TEXT)
    ax.set_ylabel("Level (dB SPL, full-scale sine = 96 dB)", color=TEXT)
    ax.set_title(f"{name.capitalize()}: frame {k}, centred at t = {t_centre:.3f} s "
                 f"(2048-sample window, {2048 / FS * 1000:.1f} ms)",
                 color=TEXT, loc="left", fontsize=11)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()

    out_dir = ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"masking_{name}_{time_s:g}s.png"
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "harpsichord", float(args[1]) if len(args) > 1 else 2.0)
