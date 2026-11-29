# NeuroLens

Real-time EEG streaming and brain-signal analysis in the browser.

NeuroLens reads EEG through [BrainFlow](https://brainflow.org), the open-source BCI library, and
streams it live over a WebSocket to a web viewer. It uses BrainFlow's **synthetic board** (16
channels at 250 Hz), so it runs with no hardware. Because every BrainFlow board shares one API,
changing the board ID is enough to read a real headset instead.

> For research and education. **Not a medical device.**

## Status

| Milestone | State |
|---|---|
| 1. Live streaming: synthetic EEG → FastAPI → WebSocket → live 16-channel viewer | ✅ |
| 2. Signal processing: filters and live band power (delta, theta, alpha, beta, gamma) | next |
| 3. Real EEG playback (PhysioNet Motor Movement/Imagery dataset) | planned |
| 4. Motor-imagery BCI: decode imagined left vs right hand (MNE, CSP + LDA) | planned |

## How it works

```
BrainFlow board ──► EEGSource.read() ──► pump (every 40 ms) ──► Hub ──► WebSocket /ws/eeg ──► browser
```

- **`backend/app/eeg_source.py`**: wraps a BrainFlow board and returns only the EEG channels, in microvolts.
- **`backend/app/main.py`**: FastAPI app. One background task reads the board 25 times a second and
  broadcasts to every connected browser. Reading in one place matters, because the board buffer
  empties on each read. Also serves `/health` (GET and HEAD) and `/api/info`.
- **`viewer/`**: a development viewer. It removes each channel's DC offset, auto-scales each row,
  and shows the scale (±µV) next to every channel name.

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

They cover the synthetic board (16 channels, 250 Hz), reads returning each sample once, `/health`,
`/api/info`, and the WebSocket pushing EEG frames.

## Engineering notes

- **One BoardShim per board type.** BrainFlow's `BoardShim` destructor checks `is_prepared()`, which
  reports on *any* session of that board type. So a stale, garbage-collected `BoardShim` can release a
  newer session and silently kill the stream. NeuroLens keeps a single instance per board type.
- **WebSocket disconnects.** The stream handler listens for the close event while it sends, so a
  closed browser tab is noticed immediately instead of leaking a connection.
