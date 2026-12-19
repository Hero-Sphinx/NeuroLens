# Decision-time sweep

The live referee guesses 2.5 s after each cue. This checks, offline, whether that is
too early or too late for each volunteer. Same decoder and split as
[decoder-results.md](decoder-results.md): train on runs 8 and 12, score on unseen run 4.

Window for decision time *t*: from max(0.5, *t* − 2) to *t* seconds after the cue (1.5 s and 2.0 s use a shorter window, because less time has passed).

**Picked** chooses each volunteer's *t* from the training runs only (5-fold cross-validation),
then scores it on the unseen run, so it is not tuned on the test data.

| Volunteer | 1.5 s | 2.0 s | 2.5 s | 3.0 s | 3.5 s | 4.0 s | Picked *t* | Picked score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60% | 67% | 67% | 80% | 93% | 100% | 2.5 s | 67% |
| 2 | 80% | 93% | 100% | 93% | 87% | 73% | 2.0 s | 93% |
| 3 | 60% | 67% | 53% | 73% | 67% | 67% | 3.5 s | 67% |
| 4 | 53% | 47% | 67% | 60% | 60% | 73% | 2.5 s | 67% |
| 5 | 53% | 53% | 47% | 53% | 47% | 53% | 2.0 s | 53% |
| 6 | 27% | 47% | 47% | 60% | 80% | 53% | 1.5 s | 27% |
| 7 | 100% | 87% | 93% | 93% | 87% | 100% | 2.5 s | 93% |
| 8 | 53% | 60% | 60% | 60% | 27% | 20% | 2.0 s | 60% |
| 9 | 27% | 73% | 80% | 53% | 47% | 27% | 4.0 s | 27% |
| 10 | 87% | 47% | 47% | 93% | 73% | 47% | 3.5 s | 73% |
| **Average** | **60%** | **64%** | **66%** | **72%** | **67%** | **61%** | | **63%** |

## What it shows

- Fixed 2.5 s (current): **66%** average on the unseen run.
- Best single fixed time: **3.0 s** at **72%** (chosen by looking at the unseen run, so treat it as an upper bound).
- Per-volunteer time picked honestly from the training runs: **63%**.

## Check on fresh volunteers (11–20)

A best time found on volunteers 1–10 could just be luck, so the same sweep runs on
volunteers the choice never looked at:

| | 1.5 s | 2.0 s | 2.5 s | 3.0 s | 3.5 s | 4.0 s | Picked per volunteer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Volunteers 1–10 | 60% | 64% | 66% | 72% | 67% | 61% | 63% |
| Volunteers 11–20 | 55% | 59% | 54% | 55% | 59% | 51% | 52% |

- 3.0 s on volunteers 1–10: 72%. On the fresh volunteers: 55% (vs 54% at 2.5 s; their own best was 2.0 s).
- Picking a time per volunteer from their training runs: 63% and 52%, vs 66% and 54% for a fixed 2.5 s.

Each unseen run has about 15 left/right trials, so one trial is about 7 points and
differences of one or two trials are noise.

**Verdict** (written by hand from the numbers above; re-check it if you regenerate): no single
decision time wins on both groups of volunteers, and picking a time per volunteer from their
training runs does slightly *worse* than the fixed time. With only about 30 training trials per
volunteer, cross-validation is too noisy to pick a time reliably. So the live referee stays at
2.5 s, which also matches the window the decoder was trained on. Per-person timing may matter
more with longer calibration sessions; that's worth revisiting with a real headset.

Regenerate with `python -m app.sweep 1 10 11 20` from `backend/`.
