"""Decode a PAC1 file to a 48 kHz mono 16-bit WAV.

Usage:  python decode.py INPUT.pac OUTPUT.wav

Needs only the .pac file: no original audio, no encoder state, no PAM.
The output has exactly the original length and is sample-aligned with it.
"""

import argparse
from pathlib import Path

from scipy.io import wavfile

from codec.decoder import decode_bytes, to_pcm16


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()

    y, hdr = decode_bytes(args.input.read_bytes())
    pcm, clipped = to_pcm16(y)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.output, hdr.fs, pcm)
    print(f"{args.output}: {hdr.length} samples at {hdr.fs} Hz "
          f"(PAM {hdr.pam_name}, target {hdr.target_bps / 1000:g} kb/s)"
          + (f", {clipped} samples clipped" if clipped else ""))


if __name__ == "__main__":
    main()
