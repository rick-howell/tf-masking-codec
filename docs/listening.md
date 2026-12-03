# Listening observations

The assignment asks for listening observations for every condition, next to
the measurements. They are collected with a notes dashboard. A blind ABX
test is available as an optional extra (below).

## Notes dashboard

```
python notes.py                 # after run_all.py; -> outputs/notes.html
```

One card per excerpt and rate:

* **Players** for the original, baseline and improved files. They play
  straight from `prepared/` and `outputs/decoded/`, so keep `notes.html` in
  `outputs/`. One shared position: switching compares the same moment.
* **Numbers:** actual rate, size, compression ratio, mean NMR against both
  thresholds, pre-echo.
* **Listen here:** times taken from the measurements:
  * onsets where the two versions' pre-echo above 1.5 kHz differs most;
  * passages where the improved version adds the most noise by the baseline
    PAM's threshold (where a loss would show);
  * passages where the baseline is worst by the improved PAM's threshold
    (where the gain should show).

  The hints point at the moments of both possible outcomes, so they steer
  attention without suggesting a verdict.
* **Notes** for each version, a verdict (improved better, baseline better, no
  difference heard, unsure) and an optional note on the difference.

Notes are saved in the browser under the excerpt and rate, so they survive
rebuilding the page after a new run. "Download notes (Markdown)" gives a
section ready for the report; "Download backup (JSON)" can be loaded back.

These notes are **not blind**: the listener knows which version is which.
The report should say so. The ABX test below removes that bias if needed.

# Optional: blind ABX test

Code: `abx.py`, `evaluation/abx_template.html`. Tests: `tests/test_abx.py`.

```
python abx.py build                          # after run_all.py; -> outputs/abx.html
python abx.py score abx_results.json         # -> outputs/abx_results.md
```

## Why ABX

The assignment asks for listening observations alongside measurements. A
single untrained listener cannot produce meaningful MUSHRA-style ratings:
MUSHRA resolves differences of a few points only with panels of about 15–20
trained listeners, hidden references and anchors. ABX suits one listener. It
is a forced choice, so the result can be tested against guessing, and short
looped clips with free switching reduce the effect of habituation and
fatigue.

ABX only answers "is there an audible difference?". To get a direction for
H1, every trial also asks, still blind, which of A and B sounded better.

## Procedure

* **Comparisons.** One per excerpt and rate (baseline vs improved), 16 trials
  each by default.
* **Clips.** 4 s per comparison. The window where the two decoded versions
  differ most is chosen (largest energy of baseline − improved, 50 ms
  steps). This is the usual critical-excerpt choice for detecting a
  difference. It looks only at the size of the difference, not at which
  version is closer to the original, so it does not favour either.
  `--start excerpt=seconds` overrides it. All versions are cut from the
  same samples with the same 10 ms fades.
* **Blinding.** In each trial, A and B are baseline and improved in random
  order (`crypto.getRandomValues`), and X is A or B at random. The listener
  is never told which is which. Scores and the mapping appear only after a
  comparison is finished.
* **Playback.** All three versions (original, baseline, improved) play
  sample-aligned; switching crossfades their gains over 5 ms, so changes
  are instant, click-free and keep the position. The original is always
  available as a reference.
* **Answers.** "X is A / X is B", then "A better / B better / no
  preference". No feedback is given during a comparison.
* **Statistics.** One-sided binomial test, P(≥ k correct | n trials,
  p = 0.5). With 16 trials, 12 correct gives p = 0.038; 11 correct gives
  p = 0.105. Preferences are counted per version, after mapping A/B back
  to baseline/improved.

Progress is saved in the browser (localStorage). The results file records
every trial: the mapping, X, the answer and the preference.

## Clip choice in practice

The clip is the 4 s window where the baseline and improved outputs differ
most. Which passage that is depends on the improvement; check it in the
built page before listening. It may not cover steady passages; a second
build with `--start` can test one, e.g. `--start speech=3.2`.

## Interpreting results

* **Detected (p < 0.05) with a preference for improved:** supports H1 for
  that condition.
* **Detected with a preference for baseline:** the change is audible and
  worse. Report it as such.
* **Not detected:** no evidence of an audible difference at that rate.
  Expected at 96 and 128 kb/s (prediction 3). This supports H0 there; it is
  not evidence that the versions are identical.
* Run several comparisons and some will reach p < 0.05 by chance (about 1
  in 20 per comparison). Read single marginal results with that in mind.
