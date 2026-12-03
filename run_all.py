"""Encode and decode every excerpt x PAM x rate; write the results table.

Usage:  python run_all.py [--pams baseline improved ...] [--rates 64 96 128]
                         [--excerpts speech harpsichord] [--final]

By default only the tuning excerpts (speech, harpsichord) are coded.
Castanets is held out: add --final (all three excerpts) only once the
improved PAM is frozen.
                         [--alloc cbr|global]

For each condition:
  1. encode prepared/<excerpt>_48k_mono.wav ->
     outputs/encoded/<excerpt>_<pam>_<rate>k_<actual>kbps.pac
     (earlier outputs of the same condition are removed first)
  2. decode that file with decode.py in a separate Python process (a fresh
     session that sees only the .pac file) -> outputs/decoded/<same>.wav
  3. check the decoded WAV is bit-identical to the encoder's own
     reconstruction, has the original length, and is sample-aligned

Results go to outputs/results.csv and outputs/results.md. Rows are merged:
a run replaces the rows of the conditions it covers and keeps all others,
so a partial run does not erase the other results. Sizes count the
whole file (header, side information, padding). Uncompressed reference:
48 kHz 16-bit mono PCM = 768 kb/s.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from codec.decoder import to_pcm16
from codec.encoder import PAMS, encode_array
from codec.mdct import imdct
from codec.quantize import ALLOCATIONS
from evaluation.tables import update_csv
from evaluation.paths import clear, labelled_stem

ROOT = Path(__file__).resolve().parent
EXCERPTS = ["speech", "harpsichord", "castanets"]
TUNING = ["speech", "harpsichord"]          # castanets is held out
OUT = ROOT / "outputs"


def alignment_lag(x: np.ndarray, y: np.ndarray, max_lag: int = 2048) -> int:
    """Lag (samples) of the cross-correlation peak; 0 means aligned."""
    n = len(x) + len(y)
    c = np.fft.irfft(np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n)), n)
    lags = np.r_[np.arange(0, max_lag + 1), np.arange(-max_lag, 0)]
    return int(lags[np.argmax(c[lags])])


def run_one(name: str, pam: str, rate_k: int, alloc: str) -> dict:
    src = ROOT / "prepared" / f"{name}_48k_mono.wav"
    _, pcm_in = wavfile.read(src)
    x = pcm_in.astype(np.float64) / 32768.0
    data, st, _, X_hat = encode_array(x, rate_k * 1000, pam, alloc)

    clear(name, pam, rate_k, OUT)
    stem = labelled_stem(name, pam, rate_k, st.actual_bps / 1000)
    enc = OUT / "encoded" / f"{stem}.pac"
    dec = OUT / "decoded" / f"{stem}.wav"
    enc.parent.mkdir(parents=True, exist_ok=True)
    enc.write_bytes(data)
    subprocess.run([sys.executable, str(ROOT / "decode.py"), str(enc), str(dec)],
                   check=True, cwd=ROOT, capture_output=True)

    _, pcm_out = wavfile.read(dec)
    expected, clipped = to_pcm16(imdct(X_hat, len(x)))
    ok = len(pcm_out) == len(pcm_in) and np.array_equal(pcm_out, expected)
    lag = alignment_lag(x, pcm_out / 32768.0)
    return dict(
        excerpt=name, pam=pam, allocation=alloc, target_kbps=rate_k,
        actual_kbps=round(st.actual_bps / 1000, 3),
        file_bytes=st.file_bytes,
        compression_ratio=round(st.compression_ratio, 2),
        header_bits=st.header_bits, side_bits=st.side_bits,
        side_pct=round(100 * st.side_bits / st.file_bits, 1),
        coef_bits=st.coef_bits, pad_bits=st.pad_bits,
        unused_bits=st.target_bits - st.file_bits,
        overflow_bits=st.unused_bits,
        reservoir_kbit=round(st.reservoir_max_bits / 1000, 1),
        buffer_s=round(st.buffer_bits / st.target_bps, 3),
        g_global=st.g_global,
        frames_over_mask=st.frames_over_mask, n_frames=st.n_frames,
        preroll_s=round(st.preroll_bits / st.target_bps, 2),
        clipped=clipped, lag=lag, decode_ok=ok,
        encoded=str(enc.relative_to(ROOT)), decoded=str(dec.relative_to(ROOT)))


RESULT_KEY = ("excerpt", "pam", "target_kbps")


def write_tables(new_rows: list[dict]) -> None:
    """Merge this run's rows into results.csv, then rewrite results.md from all rows."""
    rows = update_csv(OUT / "results.csv", new_rows, RESULT_KEY)
    cols = [("excerpt", "Excerpt"), ("pam", "PAM"), ("target_kbps", "Target kb/s"),
            ("actual_kbps", "Actual kb/s"), ("file_bytes", "File bytes"),
            ("compression_ratio", "Ratio (vs 768 kb/s)"),
            ("side_pct", "Side info %"), ("pad_bits", "Pad bits"),
            ("unused_bits", "Unused bits"), ("overflow_bits", "Unusable bits"),
            ("g_global", "G"),
            ("frames_over_mask", "Frames g>0"), ("preroll_s", "Preroll s"),
            ("buffer_s", "Decoder buffer s"),
            ("clipped", "Clipped"),
            ("decode_ok", "Decode check")]
    lines = ["| " + " | ".join(h for _, h in cols) + " |",
             "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]) for k, _ in cols) + " |")
    (OUT / "results.md").write_text(
        "# Encoding results\n\nFile sizes include the 17-byte header, side "
        "information and end padding. Reference: 48 kHz 16-bit mono PCM, "
        "768 kb/s. Constant-rate allocation: every frame earns an equal share "
        "and unused bits carry over in a reservoir capped at 0.1 s of the "
        "target rate. Unused bits: target size minus file size. Unusable bits: "
        "the part of them no frame could spend: the reservoir was full, which happens "
        "in digital silence (the 0.54 s before each excerpt starts, and "
        "the end of the harpsichord), where no frame can spend its share and "
        "the full reservoir overflows. G: the floor offset (frames are coded "
        "no finer than 1.5 G dB from their masking threshold unless the "
        "reservoir would overflow). Preroll / decoder buffer: what streaming "
        "the file at a constant rate needs.\n\n" + "\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pams", nargs="+", default=["baseline", "improved"],
                    choices=list(PAMS))
    ap.add_argument("--excerpts", nargs="+", default=TUNING, choices=EXCERPTS)
    ap.add_argument("--final", action="store_true",
                    help="all three excerpts, including the held-out castanets")
    ap.add_argument("--rates", nargs="+", type=int, default=[64, 96, 128])
    ap.add_argument("--alloc", default="cbr", choices=ALLOCATIONS)
    args = ap.parse_args()
    if args.final:
        args.excerpts = EXCERPTS

    rows = []
    for name in args.excerpts:
        for pam in args.pams:
            for rate in args.rates:
                r = run_one(name, pam, rate, args.alloc)
                rows.append(r)
                print(f"{name:12s} {pam:9s} {rate:4d}k -> {r['actual_kbps']:8.3f} kb/s, "
                      f"{r['file_bytes']:7d} B, ratio {r['compression_ratio']:5.2f}, "
                      f"decode {'OK' if r['decode_ok'] and r['lag'] == 0 else 'FAILED'}")
    OUT.mkdir(exist_ok=True)
    write_tables(rows)
    print(f"wrote {OUT / 'results.md'}")
    if not all(r["decode_ok"] and r["lag"] == 0 for r in rows):
        raise SystemExit("some conditions failed the decode check")


if __name__ == "__main__":
    main()
