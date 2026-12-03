# Encoding results

File sizes include the 17-byte header, side information and end padding. Reference: 48 kHz 16-bit mono PCM, 768 kb/s. Constant-rate allocation: every frame earns an equal share and unused bits carry over in a reservoir capped at 0.1 s of the target rate. Unused bits: target size minus file size. Unusable bits: the part of them no frame could spend: the reservoir was full, which happens in digital silence (the 0.54 s before each excerpt starts, and the end of the harpsichord), where no frame can spend its share and the full reservoir overflows. G: the floor offset (frames are coded no finer than 1.5 G dB from their masking threshold unless the reservoir would overflow). Preroll / decoder buffer: what streaming the file at a constant rate needs.

| Excerpt | PAM | Target kb/s | Actual kb/s | File bytes | Ratio (vs 768 kb/s) | Side info % | Pad bits | Unused bits | Unusable bits | G | Frames g>0 | Preroll s | Decoder buffer s | Clipped | Decode check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| speech | baseline | 64 | 61.101 | 76376 | 12.57 | 18.7 | 6 | 28992 | 28991 | -1 | 0 | 0.0 | 0.121 | 0 | True |
| speech | baseline | 96 | 91.542 | 114427 | 8.39 | 13.4 | 5 | 44584 | 44582 | -7 | 0 | 0.0 | 0.121 | 0 | True |
| speech | baseline | 128 | 121.733 | 152166 | 6.31 | 10.6 | 4 | 62672 | 62669 | -12 | 0 | 0.0 | 0.121 | 0 | True |
| speech | improved | 64 | 61.101 | 76376 | 12.57 | 18.1 | 3 | 28992 | 28988 | 2 | 264 | 0.0 | 0.121 | 0 | True |
| speech | improved | 96 | 91.406 | 114258 | 8.4 | 13.1 | 6 | 45936 | 45935 | -4 | 0 | 0.0 | 0.121 | 0 | True |
| speech | improved | 128 | 122.18 | 152725 | 6.29 | 10.3 | 5 | 58200 | 58198 | -10 | 0 | 0.0 | 0.121 | 0 | True |
| harpsichord | baseline | 64 | 56.458 | 70572 | 13.6 | 19.4 | 6 | 75424 | 75423 | -2 | 0 | 0.0 | 0.121 | 0 | True |
| harpsichord | baseline | 96 | 84.446 | 105557 | 9.09 | 13.8 | 5 | 115544 | 115542 | -7 | 0 | 0.0 | 0.121 | 0 | True |
| harpsichord | baseline | 128 | 112.095 | 140119 | 6.85 | 10.8 | 0 | 159048 | 159041 | -12 | 0 | 0.0 | 0.121 | 0 | True |
| harpsichord | improved | 64 | 56.459 | 70574 | 13.6 | 19.4 | 7 | 75408 | 75408 | -1 | 0 | 0.0 | 0.121 | 0 | True |
| harpsichord | improved | 96 | 84.448 | 105560 | 9.09 | 13.8 | 4 | 115520 | 115517 | -6 | 0 | 0.0 | 0.121 | 0 | True |
| harpsichord | improved | 128 | 112.094 | 140117 | 6.85 | 10.8 | 6 | 159064 | 159063 | -11 | 0 | 0.0 | 0.121 | 0 | True |
| castanets | baseline | 64 | 59.878 | 74847 | 12.83 | 19.4 | 4 | 41224 | 41221 | 0 | 0 | 0.0 | 0.121 | 0 | True |
| castanets | baseline | 96 | 89.438 | 111798 | 8.59 | 13.7 | 5 | 65616 | 65614 | -6 | 0 | 0.0 | 0.121 | 0 | True |
| castanets | baseline | 128 | 118.785 | 148481 | 6.47 | 10.8 | 0 | 92152 | 92145 | -11 | 0 | 0.0 | 0.121 | 0 | True |
| castanets | improved | 64 | 59.872 | 74840 | 12.83 | 18.4 | 0 | 41280 | 41273 | 3 | 316 | 0.0 | 0.121 | 0 | True |
| castanets | improved | 96 | 89.649 | 112061 | 8.57 | 13.3 | 1 | 63512 | 63506 | -3 | 0 | 0.0 | 0.121 | 0 | True |
| castanets | improved | 128 | 118.995 | 148744 | 6.45 | 10.5 | 0 | 90048 | 90041 | -8 | 0 | 0.0 | 0.121 | 0 | True |
| castanets | fitted | 64 | 59.865 | 74831 | 12.83 | 18.0 | 3 | 41352 | 41348 | 7 | 322 | 0.0 | 0.121 | 0 | True |
