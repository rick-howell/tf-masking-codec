# AAC-Style Perceptual Audio Codec

Repository: https://github.com/rick-howell/tf-masking-codec

MDCT + psychoacoustic model + bit-budgeted quantization, 48 kHz mono.

## Setup (Windows, Python 3.12)

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

## Source audio

The three EBU SQAM recordings are not in this repository. Download the
originals (the course used the copies in the QOA test-sample collection) and
put them in the project folder under these names:

    49_female_speech_english_mono.wav
    40_harpsichord_arpegio_melodious_phrase_stereo.wav
    27_castanets_single_tone_rhythm_stereo.wav

The encoded and decoded results in `outputs/` are included, so they can be
listened to without rebuilding anything.

## Prepare inputs

```
.venv/Scripts/python prepare_inputs.py
```

Takes the first 10 s of each EBU SQAM source, averages the channels, resamples
44.1 -> 48 kHz (polyphase, 160/147), and writes 16-bit PCM to `prepared/`.
Levels are not normalised.

## Encode / decode

```
.venv/Scripts/python encode.py prepared/speech_48k_mono.wav speech_64k.pac --rate 64
.venv/Scripts/python decode.py speech_64k.pac speech_64k.wav
```

`encode.py` takes a WAV, a target rate in kb/s, optionally `--pam`
(`baseline`, `improved`, or the side experiment `fitted`: the improved
PAM with frequency skirts fitted to the author's masking curves) and `--alloc` (`cbr`, the default: a constant
rate per frame with a bit reservoir capped at 0.1 s of the target rate; or
`global`, for comparison only: one noise offset for the whole file, which
needs seconds of buffering to stream). The codec runs at 48 kHz mono. Any other input,
such as the 44.1 kHz stereo SQAM originals, is converted first exactly as
`prepare_inputs.py` does it (channels averaged, polyphase resampling to
48 kHz, level unchanged; `codec/audio.py`). For the course comparisons, encode
the files in `prepared/`, which are also trimmed to the first 10 s. The file never exceeds
rate x duration bits, header and padding included. Bits the channel
delivers during digital silence cannot be spent (the reservoir is full), so
actual rates sit a few per cent below the targets; `run_all.py` reports
these unusable bits. `decode.py` needs only the
`.pac` file and writes a 16-bit WAV with the original length, sample-aligned
with the input.

## Reproduce all results

```
.venv/Scripts/python run_all.py
```

Encodes the tuning excerpts (speech, harpsichord) with the baseline and
improved PAM at 64, 96 and 128 kb/s. **Castanets is held out**: once the
improved PAM is frozen, run `run_all.py --final` to add it. Every file is named with source, model, target and actual rate,
e.g. `castanets_improved_64k_63.987kbps.wav`; earlier outputs of the same
condition are removed. Output goes to `outputs/encoded/` (.pac) and
`outputs/decoded/` (.wav). Each file is decoded by
`decode.py` in a separate Python process into `outputs/decoded/`. The decoded
WAVs are checked against the encoder's own reconstruction (bit-exact),
length and alignment. Sizes, actual rates and compression ratios go to
`outputs/results.md` and `outputs/results.csv`.

Options: `--final` (all three excerpts), `--excerpts speech`,
`--pams baseline`, `--rates 64`, `--alloc global`.

## Masking-curve figures

```
.venv/Scripts/python plot_masking_compare.py                 # the report frames (tuning excerpts)
.venv/Scripts/python plot_masking_compare.py speech 8.149    # any excerpt and time in seconds
```

Writes `figures/masking_compare_<excerpt>_<time>s.png`.
`plot_masking_surface.py` (same arguments) draws the time-frequency surface
around the frame: `figures/masking_surface_<excerpt>_<time>s.png`. The top panel shows
the input spectrum with the baseline and improved masking curves and the
threshold in quiet. The bottom panel shows the band allowances the quantizer
uses.

## Calibrating the kernel to a listener

```
.venv/Scripts/python fit_masking_curves.py        # data/masking_summary.csv
```

Fits the kernel's lower and upper slopes, corner and offset to the masked
thresholds from the author's masking-curves lab (`data/masking_summary.csv`,
copied from `MASKING_CURVES/`), by least squares with the kernel's exact
derivatives, and compares it with the baseline's Schroeder spreading, also
leaving one masker out at a time. Writes `outputs/masking_fit.md` and
`figures/masking_fit.png`. This calibration is separate: the codec
comparison does not use the fitted values.

## Evaluate and inspect

```
.venv/Scripts/python evaluate.py --excerpts speech harpsichord
.venv/Scripts/python view_pam.py
```

`evaluate.py` measures every encoded file against both PAMs' thresholds: NMR,
bands above the mask, pre-echo at detected onsets. It writes
`outputs/evaluation.md` / `.csv`. `view_pam.py` builds `outputs/pam_view.html`,
an offline page that shows what the improved PAM does: where in each excerpt
it acts, the masking curves of any frame, the time-frequency surface around
it, the bits each version spent, and the decoded audio. See
`docs/evaluation.md`.

## Listening notes

```
.venv/Scripts/python notes.py                               # -> outputs/notes.html
```

A page for writing the listening observations: per excerpt and rate, players
for original, baseline and improved (same position when switching), the key
numbers, "listen here" times from the measurements, note fields and a
verdict. Notes save in the browser and export as Markdown for the report.
See `docs/listening.md`.

## Listening test (ABX, optional)

```
.venv/Scripts/python abx.py build                           # -> outputs/abx.html
.venv/Scripts/python abx.py score abx_results.json          # -> outputs/abx_results.md
.venv/Scripts/python abx.py build --pams improved fitted --excerpts castanets --rates 64 --trials 12 --out abx_fitted.html
```

A blind ABX test of baseline vs improved for each excerpt and rate, on 4 s
clips where the versions differ most. Each trial also asks which version
sounded better, without revealing which is which. Open the page in a
browser, use headphones, download the results when done and score them.
See `docs/listening.md`.

## Tests

```
.venv/Scripts/python -m pytest -q tests
```

`tests/test_mdct.py` checks perfect reconstruction (no quantization) for
arbitrary lengths (1 sample up to 480 000), impulses on the first and last
samples, the Princen-Bradley window condition, energy conservation, and
bit-exact round trips on the three prepared excerpts.

`tests/test_quantize.py` checks the 1.5 dB step grid, that PAM-derived step
sizes put the measured noise just under each band's allowance, exact bit
counting and round trips of the frame bitstream, the per-frame budget
search, and both bit allocations on all nine excerpt/rate conditions: never
over the target; for `cbr`, causal (no frame uses bits the channel has not
yet delivered), the reservoir never over its cap, and every missing bit
accounted for as unusable; for `global`, within 0.2 % of the target.

`tests/test_pam_improved.py` checks that a steady tone gives exactly the
baseline, that stationary noise stays close to it, that an onset after
silence lowers the allowances of the frames before it (and only those), and
an encode/decode round trip. `tests/test_tf_kernel.py` checks the kernel's
peak and slopes, that it reproduces Schroeder's spreading function to
0.02 dB, and the shape of the temporal gains. `tests/test_masking_fit.py` checks the kernel's exact derivatives and the fit's Jacobian
against finite differences, and that the fit recovers known parameters.
`tests/test_tf_masking.py`
checks the sub-block grid, the envelope, the soft maximum and the frame
threshold.

`tests/test_evaluation.py` checks that per-band bits add up exactly to the
frame size, onset detection and the pre-echo window. `tests/test_pam_view.py`
checks the viewer data and its encodings.

`tests/test_paths.py` checks the output naming and the clean-up of old
files.

`tests/test_abx.py` checks the binomial p-values, the clip choice and the
scoring of a results file.

`tests/test_codec.py` checks the file header, encode -> decode for arbitrary
lengths, rejection of truncated files, that the decoder never loads the
encoder or PAM, and a command-line round trip in fresh processes (length,
alignment, size and bit-exactness), and conversion of 44.1 kHz stereo input
(level, mixdown, length).

## Quantizer and bit allocation

See `docs/quantizer.md` for the full specification: step sizes, the mapping
from PAM allowances to scale factors, the frame bitstream syntax and the bit
allocation over frames.

## Report

The report is a JAES-template LaTeX project in `report/`, with the built PDF
beside it. To rebuild its tables and figures after rerunning the
codec, the evaluation, the ABX scoring and the fit:

```
.venv/Scripts/python report/make_tables.py
.venv/Scripts/python report/make_figures.py
.venv/Scripts/python report/make_diagram.py
```

Build with `pdflatex main && bibtex main && pdflatex main && pdflatex main`
(needs the newtx fonts), or upload `report_overleaf.zip` to Overleaf.

## Submission

```
.venv/Scripts/python make_submission.py --check
```

Rebuilds `report_overleaf.zip` and `FinalProject_submission.zip`: source,
encoded and decoded files, prepared inputs and EBU originals, results,
figures, listening results and the report. It leaves out the environment,
caches, git data, the reference papers, the assignment page and the ABX
pages. `--check` unpacks the zip into a temporary folder and runs the tests
there.

## Layout

| Path | Purpose |
|---|---|
| `codec/mdct.py` | Sine window, padding/framing, MDCT, IMDCT, overlap-add |
| `codec/bands.py` | AAC 48 kHz long-window scale-factor bands (49) |
| `codec/psychoacoustic.py` | Baseline PAM: threshold in quiet, Bark spreading, masking curve, band allowances |
| `codec/psychoacoustic_improved.py` | Improved PAM: time-frequency masking surface (parameters, wiring) |
| `codec/tf_masking.py` | Sub-block grid, temporal envelope, spreading in time, frame threshold |
| `codec/tf_kernel.py` | Asymmetric hyperbolic kernel, log-time warp, temporal gains |
| `codec/quantize.py` | Scale-factor quantizer, PAM -> step sizes, bit allocation (constant rate + reservoir / global offset) |
| `codec/bitstream.py` | Bit writer/reader, Rice and Exp-Golomb codes, frame syntax |
| `codec/audio.py` | Input conversion to 48 kHz mono (shared with `prepare_inputs.py`) |
| `codec/container.py` | File header (17 bytes) |
| `codec/encoder.py` | MDCT -> PAM -> bit allocation -> bytes; PAM registry (`PAMS`) |
| `codec/decoder.py` | Bytes -> audio, using only the file |
| `encode.py`, `decode.py` | Command-line encoder and decoder |
| `plot_masking_compare.py` | Required figure: input spectrum, baseline and improved masking curves, band allowances |
| `plot_surface_render.py` | 3-D render of one masker's time-frequency surface (codec and fitted skirts) |
| `plot_masking_surface.py` | The improved PAM's time-frequency surface around a frame, and its difference from the baseline |
| `docs/pam_improved.md` | Hypothesis, equations, parameters, behaviour on the tuning excerpts |
| `docs/masking_surface_spec.md` | The author's specification of the masking surface |
| `notes.py` | Listening-notes dashboard: builds `outputs/notes.html` |
| `abx.py` | Blind ABX listening test: builds `outputs/abx.html`, scores results |
| `run_all.py` | All excerpts x PAMs x rates, decode check, results table |
| `outputs/` | Encoded files, decoded WAVs, `results.md` / `results.csv` |
| `evaluate.py` | Common-reference measurements |
| `view_pam.py` | Builds the PAM viewer, `outputs/pam_view.html` |
| `evaluation/metrics.py` | Per-band bits, noise, SMR/NMR, onset detection, pre-echo |
| `evaluation/pam_view.py` | Data for the PAM viewer |
| `evaluation/pam_view_template.html` | The PAM viewer page (data embedded by `view_pam.py`) |
| `evaluation/page_fonts.py` | Computer Modern for the offline pages |
| `evaluation/notes_template.html` | The notes page (data embedded by `notes.py`) |
| `evaluation/fonts/` | Computer Modern web fonts for the notes page (from KaTeX, MIT licence) |
| `evaluation/paths.py` | Output file names (source, model, target and actual rate) |
| `evaluation/abx_template.html` | The ABX page (audio embedded by `abx.py`) |
| `docs/listening.md` | ABX procedure, statistics, how to read the results |
| `docs/evaluation.md` | What is measured and why; how to use the PAM viewer |
| `docs/quantizer.md` | Specification of the quantizer, bitstream and bit allocation |
| `prepare_inputs.py` | Builds the 48 kHz mono test excerpts |
| `make_submission.py` | Builds `FinalProject_submission.zip` (and `report_overleaf.zip`) |
| `calibration/masking_fit.py` | Kernel fit to measured masking curves: prediction, exact Jacobian, least squares, leave-one-out |
| `fit_masking_curves.py` | Runs the fit on the lab data; table and figure |
| `data/masking_summary.csv` | The author's masked thresholds from the masking-curves lab |
| `tests/` | pytest suite |
