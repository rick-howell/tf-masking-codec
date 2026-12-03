"""AAC-style perceptual audio codec (MUE Psychoacoustics final project)."""

FS = 48000          # sample rate (Hz)
N_WIN = 2048        # MDCT window length
HOP = 1024          # hop size = number of MDCT coefficients per frame
