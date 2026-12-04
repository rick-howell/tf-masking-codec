"""Short listening clips for the README: media/<excerpt>_<rate>k_<pam>.mp4.

Usage:  python make_media.py        (needs ffmpeg on the PATH)

GitHub READMEs cannot play WAV files or <audio> tags, but they do play MP4
video that is uploaded through the github.com editor. Each clip is the
decoded audio of one condition over a still card naming it. The clips cut
the same 4 s that the blind ABX test used. Only decoded files are used; the
EBU originals are not redistributed.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.paths import find

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "media"
BG, TEXT, STRONG = "#fdf6e3", "#586e75", "#073642"
ACCENT = {"baseline": "#cb4b16", "improved": "#268bd2"}
LABEL = {"baseline": "Baseline PAM", "improved": "Time-frequency PAM"}
CLIPS = [("castanets", 64, 2.75, 4.0), ("speech", 64, 0.55, 4.0)]   # excerpt, rate, start s, length s


def card(path: Path, excerpt: str, rate: int, pam: str, kbps: float, start: float, length: float) -> None:
    """A 960 x 540 still: excerpt, rate and model, in the house style."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True})
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor=BG)
    fig.text(0.08, 0.66, LABEL[pam], color=STRONG, fontsize=44)
    fig.add_artist(plt.Rectangle((0.08, 0.6), 0.1, 0.012, color=ACCENT[pam], transform=fig.transFigure))
    fig.text(0.08, 0.44, f"{excerpt.capitalize()}, {rate} kb/s target ({kbps:.1f} kb/s actual)",
             color=TEXT, fontsize=24)
    fig.text(0.08, 0.34, f"{start:g} to {start + length:g} s of the EBU SQAM excerpt", color=TEXT, fontsize=20)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def clip(wav: Path, still: Path, out: Path, start: float, length: float) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "1", "-i", str(still),
                    "-ss", str(start), "-t", str(length), "-i", str(wav),
                    "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", "1",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)],
                   check=True)


def main() -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on the PATH")
    OUT.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    for excerpt, rate, start, length in CLIPS:
        for pam in ("baseline", "improved"):
            found = find(excerpt, pam, rate)
            if not found:
                print(f"{excerpt} {pam} {rate}k: not encoded, skipped")
                continue
            wav = found[1]
            kbps = float(wav.stem.rsplit("_", 1)[1][:-4])
            still = tmp / f"{excerpt}_{pam}.png"
            card(still, excerpt, rate, pam, kbps, start, length)
            out = OUT / f"{excerpt}_{rate}k_{pam}.mp4"
            clip(wav, still, out, start, length)
            print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB)")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
