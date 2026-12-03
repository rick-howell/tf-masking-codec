"""Names of the encoded and decoded output files.

Every output is labelled with source, model, target rate and actual rate:

    outputs/encoded/<excerpt>_<pam>_<target>k_<actual>kbps.pac
    outputs/decoded/<excerpt>_<pam>_<target>k_<actual>kbps.wav

e.g. castanets_improved_64k_63.987kbps.wav. The actual rate is the whole
file (header, side information, padding) over the excerpt's duration, in
kb/s with three decimals, as in outputs/results.md.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def stem(name: str, pam: str, rate_k: int) -> str:
    return f"{name}_{pam}_{rate_k}k"


def labelled_stem(name: str, pam: str, rate_k: int, actual_kbps: float) -> str:
    return f"{stem(name, pam, rate_k)}_{actual_kbps:.3f}kbps"


def _matches(folder: Path, name: str, pam: str, rate_k: int, ext: str) -> list[Path]:
    return sorted(folder.glob(f"{stem(name, pam, rate_k)}_*kbps.{ext}"))


def clear(name: str, pam: str, rate_k: int, out: Path = OUT) -> None:
    """Remove earlier outputs of this condition, labelled or not."""
    for folder, ext in ((out / "encoded", "pac"), (out / "decoded", "wav")):
        old = _matches(folder, name, pam, rate_k, ext)
        old.append(folder / f"{stem(name, pam, rate_k)}.{ext}")   # pre-label names
        for f in old:
            if f.exists():
                f.unlink()


def find(name: str, pam: str, rate_k: int, out: Path = OUT) -> tuple[Path, Path] | None:
    """(pac, wav) of a condition, or None if it has not been encoded."""
    pacs = _matches(out / "encoded", name, pam, rate_k, "pac")
    wavs = _matches(out / "decoded", name, pam, rate_k, "wav")
    if not pacs or not wavs:
        return None
    if len(pacs) > 1 or len(wavs) > 1:
        raise RuntimeError(f"several outputs for {stem(name, pam, rate_k)}; "
                           f"re-run run_all.py for this condition")
    return pacs[0], wavs[0]
