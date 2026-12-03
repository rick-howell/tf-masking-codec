"""Prepare the common test excerpts: first 10 s, 48 kHz, mono, 16-bit PCM.

Sources are the EBU SQAM WAVs (44.1 kHz, 16-bit, 2 channels). Channels are
averaged and the signal is resampled 44.1 -> 48 kHz with a polyphase filter
(scipy.signal.resample_poly, up 160 / down 147); see codec/audio.py. 100 ms of extra audio past
10 s is resampled and then trimmed, so the resampling filter does not fade
the last few milliseconds. Levels are not normalised.

Usage:  python prepare_inputs.py
Output: prepared/{speech,harpsichord,castanets}_48k_mono.wav
"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile

from codec.audio import resample_to, to_float, to_mono

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "prepared"
FS_OUT = 48000
DURATION = 10.0
SOURCES = {
    "speech": "49_female_speech_english_mono.wav",
    "harpsichord": "40_harpsichord_arpegio_melodious_phrase_stereo.wav",
    "castanets": "27_castanets_single_tone_rhythm_stereo.wav",
}


def prepare(src: Path) -> tuple[np.ndarray, dict]:
    fs_in, data = wavfile.read(src)
    x = to_mono(to_float(data))
    x = x[:int(round((DURATION + 0.1) * fs_in))]
    x = resample_to(x, fs_in, FS_OUT)
    x = x[:int(DURATION * FS_OUT)]
    pcm = np.round(x * 32768.0)
    n_clip = int(np.sum((pcm > 32767) | (pcm < -32768)))
    pcm = np.clip(pcm, -32768, 32767).astype(np.int16)
    info = dict(fs_in=fs_in, ch_in=data.shape[1] if data.ndim == 2 else 1,
                samples=len(pcm),
                peak_dbfs=20 * np.log10(np.max(np.abs(x)) + 1e-12),
                rms_dbfs=20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12),
                clipped=n_clip)
    return pcm, info


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, fname in SOURCES.items():
        pcm, info = prepare(ROOT / fname)
        dst = OUT / f"{name}_48k_mono.wav"
        wavfile.write(dst, FS_OUT, pcm)
        print(f"{name:12s} {info['fs_in']} Hz x{info['ch_in']} -> {dst.name}: "
              f"{info['samples']} samples, peak {info['peak_dbfs']:.2f} dBFS, "
              f"RMS {info['rms_dbfs']:.2f} dBFS, clipped {info['clipped']}")


if __name__ == "__main__":
    main()
