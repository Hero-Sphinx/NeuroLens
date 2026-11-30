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

from .dsp import StreamFilter, band_powers
from .eeg_source import EEGSource
from .playback import PlaybackSource, load_physionet

TICK_SECONDS = 0.04          # 25 updates per second: smooth to the eye, light on the network
BAND_WINDOW_SECONDS = 2      # band power looks at the last 2 seconds of clean signal
BAND_EVERY_TICKS = 6         # ...and is re-measured about 4 times a second


def make_source() -> EEGSource | PlaybackSource:
    """NEUROLENS_SOURCE=physionet replays real EEG; anything else uses BrainFlow's synthetic board."""
    if os.environ.get("NEUROLENS_SOURCE", "synthetic").lower() == "physionet":
        return load_physionet(int(os.environ.get("NEUROLENS_SUBJECT", "1")),
                              int(os.environ.get("NEUROLENS_RUN", "4")))
    return EEGSource()
VIEWER_DIR = Path(__file__).resolve().parents[2] / "viewer"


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


async def pump(source: EEGSource | PlaybackSource, hub: Hub) -> None:
    """Read, clean, measure, broadcast. Filtering happens even with no viewers,
    so the filter's memory stays continuous when someone connects."""
    rate, n = source.info.sampling_rate, len(source.info.channel_names)
    clean = StreamFilter(rate, n)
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
        if not hub.clients:
            continue
        frame: dict = {"samples": filtered.round(2).tolist()}
        if (marker := source.marker()) is not None:
            frame["marker"] = marker              # rest / left / right, recordings only
        if tick % BAND_EVERY_TICKS == 0 and window.shape[1] >= rate:
            # Average over all channels: one simple "brain state" summary for the bars.
            frame["bands"] = {k: round(float(v.mean()), 4) for k, v in band_powers(window, rate).items()}
        hub.publish(frame)


@asynccontextmanager
async def lifespan(app: FastAPI):
    source = make_source()
    source.start()
    hub = Hub()
    app.state.source, app.state.hub = source, hub
    task = asyncio.create_task(pump(source, hub))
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
