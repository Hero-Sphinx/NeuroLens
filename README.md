# NeuroLens

Real-time EEG streaming, brain-signal analysis and a motor-imagery BCI in the browser.

NeuroLens reads EEG through [BrainFlow](https://brainflow.org), the open-source BCI library, and
streams it live over a WebSocket to a web viewer. It runs with no hardware, in two modes:

- **Synthetic:** BrainFlow's synthetic board (16 channels at 250 Hz). Because every BrainFlow board
  shares one API, changing the board ID is enough to read a real headset instead.
- **Real EEG playback:** recordings from the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/),
  replayed at real speed, with a label showing what the volunteer was doing: resting, or imagining
  moving their left or right hand.

![NeuroLens replaying real EEG: the volunteer imagines their right hand, C3 goes quieter, and the decoder guesses right](docs/screenshots/week-4-decoder.png)

> For research and education. **Not a medical device.**

## Status

| Milestone | State |
|---|---|
| 1. Live streaming: synthetic EEG → FastAPI → WebSocket → live 16-channel viewer | ✅ |
| 2. Signal processing: filters and live band power (delta, theta, alpha, beta, gamma) | ✅ |
| 3. Real EEG playback (PhysioNet Motor Movement/Imagery dataset) | ✅ |
| 4. Motor-imagery BCI: decode imagined left vs right hand (MNE, CSP + LDA) | ✅ |
| 5. Blink removal (ICA), and per-electrode views | next |

## How it works

```
BrainFlow board ──► EEGSource.read() ──► filter ──► band power ──► Hub ──► WebSocket /ws/eeg ──► browser
                                          (pump, every 40 ms)
```

- **`backend/app/eeg_source.py`**: wraps a BrainFlow board and returns only the EEG channels, in microvolts.
- **`backend/app/main.py`**: FastAPI app. One background task reads the board 25 times a second and
  broadcasts to every connected browser. Reading in one place matters, because the board buffer
  empties on each read. Also serves `/health` (GET and HEAD) and `/api/info`.
- **`backend/app/playback.py`**: `PlaybackSource` replays a recording at its real speed, looping, with
  the same interface as `EEGSource`, plus `marker()` (rest, left or right). `load_physionet()`
  downloads one recording the first time (about 2.5 MB, into `backend/data/`, which is not committed)
  and keeps 16 electrodes over the motor cortex.
- **`backend/app/decoder.py`**: the motor-imagery decoder (see below), plus `TrialReferee`, which
  makes one official guess per trial, 2.5 s after the cue, and keeps score.
- **`backend/app/hand_areas.py`**: `HandAreaMeter`, the C3/C4 change from rest (ERD) and its per-hand averages.
- **`backend/app/evaluate.py`**: scores the decoder on many volunteers and writes
  [`docs/decoder-results.md`](docs/decoder-results.md), plus a JSON copy the viewer reads for the
  cross-volunteer average.
- **`backend/app/sweep.py`**: the offline decision-time sweep (see below), written to
  [`docs/decision-time-sweep.md`](docs/decision-time-sweep.md).
- **`backend/app/dsp.py`**: signal processing.
  - `StreamFilter`: a 1 Hz high-pass filter (removes drift and DC offset) plus a 60 Hz notch filter
    (removes mains hum). It keeps the filter state between 40 ms chunks, so the joins are seamless.
  - `band_powers`: Welch's method over the last 2 seconds, giving each band's share of the signal
    (delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz).
- **`viewer/`**: the live screen. It shows:
  - 16 auto-scaled EEG traces, with the hand areas (C3, C4) highlighted;
  - the decoder test: what the volunteer is imagining vs what the decoder guesses, with a running score,
    and this volunteer's unseen-run score next to the average volunteer's (so a strong volunteer isn't
    mistaken for a typical one);
  - a C3 vs C4 meter: the change in mu + beta power from rest, live and averaged per hand, so you
    can watch the opposite side drop more (C3 in orange for the right hand, C4 in purple for the left);
  - live bars for the five brain-wave bands;
  - a scale switch: **Auto zoom** (each row fits its own wave) or a **fixed ±50/100/200 µV** for every
    row, so a quieter wave really looks smaller.

  It works on phones too.

## The decoder: guessing the imagined hand

Imagining a hand makes the mu (8–13 Hz) and beta (13–30 Hz) rhythms go quieter over the
**opposite** side of the head: the left hand quietens C4, and the right hand quietens C3.
NeuroLens learns to spot that difference:

1. **Band-pass 8–30 Hz**, which keeps only mu and beta.
2. **CSP (Common Spatial Patterns)** finds the 4 weighted mixes of electrodes whose power differs
   most between left and right trials.
3. **Log-power** of each mix gives 4 numbers per trial.
4. **LDA (Linear Discriminant Analysis)** draws the best line between left and right.

**Honest testing:** for each volunteer, the decoder trains on runs 8 and 12, then is tested on
run 4, which it has never seen. The live demo replays that unseen run.

| | Accuracy on the unseen run |
|---|---|
| Volunteer 7 (the live demo) | 93% |
| Average, volunteers 1–10 | 66% |
| Chance | 50% |

Results vary a lot between people (from 47% to 100%), which is well known in BCI research. The
full table is in [`docs/decoder-results.md`](docs/decoder-results.md); regenerate it with
`python -m app.evaluate` from `backend/`. The live demo uses volunteer 7, a clear case, so the viewer
shows its 93% right next to the 66% average.

**When to guess?** The referee guesses 2.5 s after each cue. An offline sweep
([`docs/decision-time-sweep.md`](docs/decision-time-sweep.md)) tried 1.5–4.0 s for every volunteer.
3.0 s looked best on volunteers 1–10 (72% vs 66%), but on fresh volunteers 11–20 it did no better
(55% vs 54%). Picking a time per person from their own training runs did slightly worse. With about
30 training trials per person, there isn't enough data to tune timing reliably, so 2.5 s stays.
Regenerate with `python -m app.sweep` from `backend/`.

## Run it

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8765
```

Open http://localhost:8765.

To replay real EEG instead (PowerShell; on macOS/Linux use `NEUROLENS_SOURCE=physionet uvicorn ...`):

```powershell
$env:NEUROLENS_SOURCE = "physionet"   # optional: NEUROLENS_SUBJECT (1–109, default 7), NEUROLENS_DECODER=off
uvicorn app.main:app --port 8765
```

## Tests

```bash
cd backend
python -m pytest
```

They cover:

- **Streaming:** the synthetic board (16 channels, 250 Hz), reads returning each sample once,
  `/health`, `/api/info`, and the WebSocket pushing filtered EEG and band powers.
- **Decoder**, on fake trials that copy the real effect:
  - it learns the left/right difference and scores well on fresh trials;
  - guesses come with a confidence;
  - only left/right cues become trials;
  - the referee makes exactly one guess per trial, at 2.5 s;
  - the decision-time sweep cuts the right windows and picks a time without peeking at the test run;
  - the API reports the cross-volunteer average next to the live volunteer's score;
  - the C3/C4 power shows which side went quiet;
  - on real data, volunteer 7 beats chance on the unseen run.
- **Playback**, with a fake clock: samples come out at real speed, the recording loops, the label
  follows the recording, only imagery runs are accepted, and the real PhysioNet file loads.
- **Signal processing**, using signals whose answer is known in advance:
  - the high-pass filter removes a 500 µV offset but keeps a 10 Hz wave at full size;
  - the notch filter squashes 60 Hz hum;
  - filtering in chunks equals filtering all at once;
  - pure sine waves land in the right band;
  - band shares add up to 1;
  - a faked "eyes closed" alpha rhythm is detected.

## Engineering notes

- **One BoardShim per board type.** BrainFlow's `BoardShim` destructor checks `is_prepared()`, which
  reports on *any* session of that board type. So a stale, garbage-collected `BoardShim` can release a
  newer session and silently kill the stream. NeuroLens keeps a single instance per board type.
  **If you copy the BrainFlow wrapper** (`backend/app/eeg_source.py`), keep `_board_for()`: never create
  a fresh `BoardShim` for each start/stop, and release boards at exit (`_release_boards`).
- **WebSocket disconnects.** The stream handler listens for the close event while it sends, so a
  closed browser tab is noticed immediately instead of leaking a connection.

## Screenshots

One per milestone, in [`docs/screenshots/`](docs/screenshots/): week 1 (live stream), week 2 (filters
and band power), week 3 (real EEG with labels), week 4 (the decoder, on desktop and phone).

New to EEG? [`docs/brain-waves-cheat-sheet.pdf`](docs/brain-waves-cheat-sheet.pdf) explains what each
wave means, in plain English.

## Author

Built by **Abdullahi Salami** ([@Hero-Sphinx](https://github.com/Hero-Sphinx)), a software developer
working where software meets the brain: EEG, brain-computer interfaces and medical software.

## Data credit

Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. *BCI2000: A General-Purpose
Brain-Computer Interface (BCI) System.* IEEE Transactions on Biomedical Engineering 51(6):1034–1043, 2004.
Goldberger, A. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220, 2000.
