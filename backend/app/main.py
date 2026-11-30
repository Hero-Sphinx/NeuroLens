"""NeuroLens backend: streams live EEG to browsers over a WebSocket.

One background task reads the board every 40 ms (25 times a second) and broadcasts
the new samples to every connected browser. Reading in one place matters: the board
buffer empties on each read, so if every browser read it directly they would steal
samples from each other.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import numpy as np

from .decoder import TEST_RUN, Decoder, TrialReferee, train_for_subject
from .dsp import StreamFilter, band_power_uv2, band_powers
from .eeg_source import EEGSource
from .playback import PlaybackSource, load_physionet

TICK_SECONDS = 0.04          # 25 updates per second: smooth to the eye, light on the network
BAND_WINDOW_SECONDS = 2      # band power looks at the last 2 seconds of clean signal
BAND_EVERY_TICKS = 6         # ...and is re-measured about 4 times a second


VIEWER_DIR = Path(__file__).resolve().parents[2] / "viewer"
MOTOR_BAND_HZ = (8.0, 30.0)  # mu + beta: the rhythms that quieten when a hand moves or is imagined

# Volunteer 7 is the default demo because the decoder reads them well (93% on an unseen run).
# Across volunteers 1-10 the average is about 66%; see docs/decoder-results.md.
DEFAULT_SUBJECT = 7


def make_source() -> EEGSource | PlaybackSource:
    """NEUROLENS_SOURCE=physionet replays real EEG; anything else uses BrainFlow's synthetic board."""
    if os.environ.get("NEUROLENS_SOURCE", "synthetic").lower() == "physionet":
        return load_physionet(int(os.environ.get("NEUROLENS_SUBJECT", DEFAULT_SUBJECT)),
                              int(os.environ.get("NEUROLENS_RUN", TEST_RUN)))
    return EEGSource()


def make_decoder(source: EEGSource | PlaybackSource) -> Decoder | None:
    """Recordings get a decoder trained on the SAME volunteer's other runs. A live headset has
    no labels to train from, so it gets none (training on yourself comes later)."""
    if not isinstance(source, PlaybackSource) or os.environ.get("NEUROLENS_DECODER", "on") == "off":
        return None
    return train_for_subject(int(os.environ.get("NEUROLENS_SUBJECT", DEFAULT_SUBJECT)))


class Hub:
    """Fans one stream of EEG frames out to every connected browser."""

    def __init__(self) -> None:
        self.clients: set[asyncio.Queue] = set()

    def join(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=50)
        self.clients.add(q)
        return q

    def leave(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    def publish(self, frame: dict) -> None:
        for q in list(self.clients):
            if q.full():               # a slow browser drops its oldest frame instead of slowing everyone
                q.get_nowait()
            q.put_nowait(frame)


async def pump(source: EEGSource | PlaybackSource, hub: Hub, decoder: Decoder | None = None) -> None:
    """Read, clean, measure, guess, broadcast. Filtering happens even with no viewers,
    so the filter's memory stays continuous when someone connects."""
    rate, names = source.info.sampling_rate, source.info.channel_names
    n = len(names)
    c3, c4 = (names.index(ch) if ch in names else None for ch in ("C3", "C4"))
    clean = StreamFilter(rate, n)
    referee = TrialReferee(decoder) if decoder else None
    window = np.zeros((n, 0))
    tick = 0
    while True:
        await asyncio.sleep(TICK_SECONDS)
        samples = source.read()
        if not samples.shape[1]:
            continue
        filtered = clean.apply(samples)
        window = np.hstack([window, filtered])[:, -rate * BAND_WINDOW_SECONDS:]
        tick += 1
        marker = source.marker()
        verdict = referee.update(marker, samples.shape[1], window) if referee else None
        if not hub.clients:
            continue
        frame: dict = {"samples": filtered.round(2).tolist()}
        if marker is not None:
            frame["marker"] = marker              # rest / left / right, recordings only
        if verdict:
            frame["trial"] = verdict
            frame["score"] = {"correct": referee.correct, "total": referee.total, "recent": referee.recent}
        if tick % BAND_EVERY_TICKS == 0 and window.shape[1] >= rate:
            # Average over all channels: one simple "brain state" summary for the bars.
            frame["bands"] = {k: round(float(v.mean()), 4) for k, v in band_powers(window, rate).items()}
            if c3 is not None and c4 is not None:
                power = band_power_uv2(window[[c3, c4]], rate, MOTOR_BAND_HZ)
                frame["motor"] = {"C3": round(float(power[0]), 2), "C4": round(float(power[1]), 2)}
            if referee and window.shape[1] >= referee.trial_samples:
                g = decoder.guess(window[:, -referee.trial_samples:])
                frame["guess"] = {"label": g.label, "confidence": g.confidence}
        hub.publish(frame)


@asynccontextmanager
async def lifespan(app: FastAPI):
    source = make_source()
    decoder = make_decoder(source)
    source.start()
    hub = Hub()
    app.state.source, app.state.hub, app.state.decoder = source, hub, decoder
    task = asyncio.create_task(pump(source, hub, decoder))
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        source.stop()


app = FastAPI(title="NeuroLens", lifespan=lifespan)


@app.api_route("/health", methods=["GET", "HEAD"])
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/api/decoder")
async def decoder_info() -> dict:
    d: Decoder | None = app.state.decoder
    if d is None:
        return {"enabled": False}
    return {"enabled": True, "method": "CSP + LDA, 8-30 Hz", "train_runs": [8, 12], "test_run": TEST_RUN,
            "cv_accuracy": round(d.cv_accuracy, 3), "test_accuracy": round(d.test_accuracy, 3)}


@app.get("/api/info")
async def info() -> dict:
    i = app.state.source.info
    return {"board": i.board, "sampling_rate": i.sampling_rate, "channels": i.channel_names}


@app.websocket("/ws/eeg")
async def eeg_stream(ws: WebSocket) -> None:
    """Send frames while also listening, so a closed browser is noticed straight away
    (otherwise the handler would wait forever for the next frame and leak the connection)."""
    await ws.accept()
    hub: Hub = app.state.hub
    q = hub.join()

    async def send_frames() -> None:
        while True:
            await ws.send_json(await q.get())

    async def wait_for_close() -> None:
        while (await ws.receive())["type"] != "websocket.disconnect":
            pass

    sender = asyncio.create_task(send_frames())
    watcher = asyncio.create_task(wait_for_close())
    try:
        await asyncio.wait({sender, watcher}, return_when=asyncio.FIRST_COMPLETED)
    except WebSocketDisconnect:
        pass
    finally:
        for t in (sender, watcher):
            t.cancel()
        hub.leave(q)


# The development viewer (the Next.js frontend comes later).
app.mount("/", StaticFiles(directory=VIEWER_DIR, html=True), name="viewer")
