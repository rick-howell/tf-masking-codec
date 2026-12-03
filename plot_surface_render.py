"""3-D render of the masking surface of a single masker.

Usage:  python plot_surface_render.py   ->  figures/surface_render.png

One band of noise, 1 Bark wide at 8 Bark (about 920 Hz), lasting 100 ms.
Left: the surface as the codec uses it (Schroeder's frequency skirts, the
temporal parameters of codec.psychoacoustic_improved.TFParams). Right: the
same, with the frequency skirts fitted to the author's masking curves
(calibration/masking_fit.py). Levels in dB relative to the masker's
plateau, cut at -60 dB.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration.masking_fit import SCHROEDER, fit
from codec.psychoacoustic import hz_to_bark
from codec.psychoacoustic_improved import DEFAULT
from codec.tf_kernel import masker_surface_db
from fit_masking_curves import DEFAULT_CSV, load

ROOT = Path(__file__).resolve().parent
FLOOR_DB = -60.0
CENTRE_BARK, WIDTH_BARK, DURATION_MS = 8.0, 1.0, 100.0


def bark_to_hz(z: np.ndarray) -> np.ndarray:
    """Inverse of hz_to_bark by interpolation on a fine grid."""
    f = np.geomspace(20.0, 20000.0, 4000)
    return np.interp(z, hz_to_bark(f), f)


def surface(z, t, slopes) -> np.ndarray:
    p = DEFAULT
    s = masker_surface_db(z, t, bark_to_hz(z),
                          (CENTRE_BARK - WIDTH_BARK / 2, CENTRE_BARK + WIDTH_BARK / 2),
                          DURATION_MS, slopes, p.pre_db_per_ms, p.post_db_per_ms,
                          p.post_tau_ms, p.corner_ms, p.sharpness_per_ms, p.rho_floor)
    return np.maximum(s, FLOOR_DB)


def draw(ax, z, t, s, title):
    tt, zz = np.meshgrid(t, z)
    ax.plot_surface(tt, zz, s, cmap="viridis", vmin=FLOOR_DB, vmax=0, rstride=1, cstride=1,
                    linewidth=0, antialiased=True)
    ax.set_xlabel("Time (ms)", labelpad=4)
    ax.set_ylabel("Critical-band rate (Bark)", labelpad=4)
    ax.set_zlabel("Threshold re plateau (dB)", labelpad=4)
    ax.set_zlim(FLOOR_DB, 0)
    ax.view_init(elev=24, azim=-58)
    ax.set_title(title, fontsize=10)


def main() -> Path:
    z = np.linspace(3.0, 16.0, 131)
    t = np.linspace(-40.0, 260.0, 151)
    data = load(DEFAULT_CSV)
    fitted = fit(data).theta
    fig = plt.figure(figsize=(12, 5), dpi=150)
    draw(fig.add_subplot(1, 2, 1, projection="3d"), z, t,
         surface(z, t, (SCHROEDER["a"], SCHROEDER["b"], SCHROEDER["w"])),
         "(a) As used in the codec (Schroeder's skirts)")
    draw(fig.add_subplot(1, 2, 2, projection="3d"), z, t,
         surface(z, t, (fitted["a"], fitted["b"], fitted["w"])),
         "(b) Frequency skirts fitted to the author's ears")
    fig.tight_layout()
    out = ROOT / "figures" / "surface_render.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
