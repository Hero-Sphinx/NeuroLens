# NeuroLens

Real-time EEG streaming and brain-signal analysis in the browser.

NeuroLens reads EEG through [BrainFlow](https://brainflow.org), the open-source BCI library, and
streams it live over a WebSocket to a web viewer. It uses BrainFlow's **synthetic board** (16
channels at 250 Hz), so it runs with no hardware. Because every BrainFlow board shares one API,
changing the board ID is enough to read a real headset instead.

![NeuroLens live viewer: 16 filtered EEG channels and live brain-wave band bars](docs/viewer.png)

> For research and education. **Not a medical device.**

## Status

| Milestone | State |
|---|---|
| 1. Live streaming: synthetic EEG → FastAPI → WebSocket → live 16-channel viewer | ✅ |
| 2. Signal processing: filters and live band power (delta, theta, alpha, beta, gamma) | ✅ |
| 3. Real EEG playback (PhysioNet Motor Movement/Imagery dataset) | next |
| 4. Motor-imagery BCI: decode imagined left vs right hand (MNE, CSP + LDA) | planned |

## How it works

```
BrainFlow board ──► EEGSource.read() ──► filter ──► band power ──► Hub ──► WebSocket /ws/eeg ──► browser
                                          (pump, every 40 ms)
```

- **`backend/app/eeg_source.py`**: wraps a BrainFlow board and returns only the EEG channels, in microvolts.
- **`backend/app/main.py`**: FastAPI app. One background task reads the board 25 times a second and
  broadcasts to every connected browser. Reading in one place matters, because the board buffer
  empties on each read. Also serves `/health` (GET and HEAD) and `/api/info`.
- **`backend/app/dsp.py`**: signal processing.
  - `StreamFilter`: a 1 Hz high-pass filter (removes drift and DC offset) plus a 60 Hz notch filter
    (removes mains hum). It keeps the filter state between 40 ms chunks, so the joins are seamless.
  - `band_powers`: Welch's method over the last 2 seconds, giving each band's share of the signal
    (delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz).
- **`viewer/`**: a development viewer. It shows 16 auto-scaled channels with their scale (±µV),
  plus live bars for the five brain-wave bands.

## Run it

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8765
```

Open http://localhost:8765.

## Tests

```bash
cd backend
python -m pytest
```

They cover:

- **Streaming:** the synthetic board (16 channels, 250 Hz), reads returning each sample once,
  `/health`, `/api/info`, and the WebSocket pushing filtered EEG and band powers.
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
- **WebSocket disconnects.** The stream handler listens for the close event while it sends, so a
  closed browser tab is noticed immediately instead of leaking a connection.
