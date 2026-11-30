# Decoder results

CSP + LDA on 16 motor-area electrodes, 8-30 Hz. For each volunteer: trained on runs 8 and 12, then tested on run 4, which it never saw.
Chance (guessing at random) is 50%. Each run has about 15 left/right trials, so one trial is about 7 points.

| Volunteer | Practice (5-fold cross-validation) | Unseen run |
|---:|---:|---:|
| 1 | 60% | 67% |
| 2 | 83% | 100% |
| 3 | 40% | 53% |
| 4 | 73% | 67% |
| 5 | 67% | 47% |
| 6 | 30% | 47% |
| 7 | 100% | 93% |
| 8 | 53% | 60% |
| 9 | 30% | 80% |
| 10 | 57% | 47% |
| **Average** | | **66%** |

Some people's EEG shows the left/right difference clearly and some barely at all, which is
well known in BCI research. The live demo uses volunteer 7, a clear case.

Regenerate with `python -m app.evaluate 1 10` from `backend/`.
