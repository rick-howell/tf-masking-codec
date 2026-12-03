"""Encode a 48 kHz mono WAV to a PAC1 file at a fixed bitrate.

Usage:  python encode.py INPUT.wav OUTPUT.pac --rate 64 [--pam baseline]
                        [--alloc cbr|global]

The codec runs at 48 kHz mono. Any other input (e.g. the 44.1 kHz stereo
EBU SQAM originals) is converted first, exactly as prepare_inputs.py does:
channels averaged, polyphase resampling to 48 kHz, level unchanged
(codec/audio.py). The decoded file is then 48 kHz mono.

--rate is the target in kb/s (64, 96, 128, ...). The file never exceeds
rate x duration bits, header and padding included.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from codec import FS
from codec.audio import to_codec_input
from codec.encoder import PAMS, encode_array
from codec.quantize import ALLOCATIONS


def read_input(path: Path) -> tuple[np.ndarray, str]:
    """Read any PCM/float WAV and convert it to 48 kHz mono float.

    Returns the signal and a note describing any conversion.
    """
    fs, data = wavfile.read(path)
    ch = 1 if data.ndim == 1 else data.shape[1]
    try:
        x = to_codec_input(data, fs)
    except ValueError as e:
        raise SystemExit(f"{path}: {e}")
    note = "" if (fs == FS and ch == 1) else (
        f"converted {fs} Hz, {ch} ch -> {FS} Hz mono "
        f"({len(x)} samples, {len(x) / FS:.3f} s)")
    return x, note


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--rate", type=float, required=True, help="target kb/s")
    ap.add_argument("--pam", default="baseline", choices=sorted(PAMS))
    ap.add_argument("--alloc", default="cbr", choices=ALLOCATIONS,
                    help="bit allocation over frames (default: cbr, constant rate + 0.1 s reservoir)")
    args = ap.parse_args()

    x, note = read_input(args.input)
    if note:
        print(f"{args.input}: {note}")
    data, st, _, _ = encode_array(x, int(round(args.rate * 1000)), args.pam,
                                  args.alloc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(f"{args.output}: {st.file_bytes} bytes, {st.duration:.3f} s, "
          f"target {st.target_bps / 1000:g} kb/s, actual "
          f"{st.actual_bps / 1000:.2f} kb/s, ratio {st.compression_ratio:.2f}:1 "
          f"(PAM {st.pam}, {st.allocation} allocation"
          + (f", G = {st.g_global}" if st.g_global is not None else "")
          + (f", {st.unused_bits} bits unusable in digital silence" if st.unused_bits else "")
          + f"; side info {100 * st.side_bits / st.file_bits:.1f} %, "
          f"{st.frames_over_mask}/{st.n_frames} frames above mask)")


if __name__ == "__main__":
    main()
