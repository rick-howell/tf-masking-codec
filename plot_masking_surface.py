"""The improved PAM's time-frequency masking surface around one frame.

Usage:  python plot_masking_surface.py                  # the report frames
        python plot_masking_surface.py speech 0.576     # any excerpt / time

Output: figures/masking_surface_<excerpt>_<time>s.png

Top: the surface T(f, t) itself, per 5.33 ms sub-block (dB SPL, threshold
in quiet included). Bottom: the surface T(f, t) minus the
baseline's threshold for the frame that owns each sub-block: blue where the
surface is stricter than the baseline (before onsets), red where it is more
lenient. The dashed box is the selected frame's 2048-sample window; its
synthesis-window power is drawn at the bottom.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from codec import FS, HOP
from codec import tf_masking as tf
from codec.mdct import mdct, sine_window
from codec.psychoacoustic import analyze as baseline_analyze, fft_freqs
from codec.psychoacoustic_improved import analyze as improved_analyze

ROOT = Path(__file__).resolve().parent
SURFACE, TEXT, TEXT_2 = "#fcfcfb", "#0b0b0b", "#52514e"
SPAN_MS = 64.0                     # shown either side of the frame centre
REPORT_FRAMES = [("speech", 0.576), ("speech", 6.485)]


def load(name: str) -> np.ndarray:
    _, data = wavfile.read(ROOT / "prepared" / f"{name}_48k_mono.wav")
    return data.astype(np.float64) / 32768.0


def surface_minus_baseline(base, impr) -> np.ndarray:
    """(S, 1025) surface dB minus the owner frame's baseline threshold dB."""
    owner = tf.owner_frames(impr.surface_db.shape[0], base.global_db.shape[0])
    return impr.surface_db - base.global_db[owner]


def plot(name: str, time_s: float) -> Path:
    x = load(name)
    X = mdct(x)
    base, impr = baseline_analyze(x, X), improved_analyze(x, X)
    k = int(round(time_s * FS / HOP))
    sub_ms = 1000.0 * tf.SUB / FS
    centre_ms = 1000.0 * (k + 1) * HOP / FS          # frame k centre, padded time
    t_ms = (np.arange(impr.surface_db.shape[0]) + 0.5) * sub_ms - centre_ms
    show = np.abs(t_ms) <= SPAN_MS
    f = fft_freqs()[1:]
    diff = surface_minus_baseline(base, impr)[show, 1:]
    level = impr.surface_db[show, 1:]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.5), dpi=150, sharex=True,
                                 facecolor=SURFACE)
    edges_t = np.r_[t_ms[show] - sub_ms / 2, t_ms[show][-1] + sub_ms / 2]
    edges_f = np.r_[f - 11.7, f[-1] + 11.7]
    m1 = a1.pcolormesh(edges_t, edges_f, level.T, cmap="magma", vmin=-10, vmax=80, shading="flat")
    fig.colorbar(m1, ax=a1, label="Surface T (dB SPL)")
    m2 = a2.pcolormesh(edges_t, edges_f, diff.T, cmap="RdBu_r", vmin=-30, vmax=30, shading="flat")
    fig.colorbar(m2, ax=a2, label="Surface minus baseline threshold (dB)")
    w = tf.subblock_weights(sine_window())
    win_t = (np.arange(tf.PER_WIN) - tf.PER_WIN / 2 + 0.5) * sub_ms
    for ax in (a1, a2):
        ax.set_yscale("log")
        ax.set_ylim(50, 20000)
        ax.set_ylabel("Frequency (Hz)", color=TEXT)
        ax.axvline(-1000 * HOP / FS, color="white" if ax is a1 else TEXT_2, ls="--", lw=1)
        ax.axvline(1000 * HOP / FS, color="white" if ax is a1 else TEXT_2, ls="--", lw=1)
        ax.set_facecolor(SURFACE)
    a2.plot(win_t, 50 * 10 ** (1.2 * w), color=TEXT, lw=1.2, label="Frame's noise power (synthesis window²)")
    a2.legend(loc="upper left", fontsize=8, frameon=False)
    a2.set_xlabel(f"Time relative to the centre of frame {k} (ms); dashed: its 2048-sample window", color=TEXT)
    a1.set_title(f"{name.capitalize()}, frame {k} (t = {k * HOP / FS:.3f} s): time-frequency masking surface, "
                 f"{sub_ms:.2f} ms sub-blocks", color=TEXT, loc="left", fontsize=10)
    fig.tight_layout()
    out = ROOT / "figures" / f"masking_surface_{name}_{time_s:g}s.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        plot(args[0], float(args[1]) if len(args) > 1 else 1.0)
    else:
        for name, t in REPORT_FRAMES:
            plot(name, t)
