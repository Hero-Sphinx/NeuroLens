"""NeuroLens backend: streams live EEG to browsers over a WebSocket.

One background task reads the board every 40 ms (25 times a second) and broadcasts
the new samples to every connected browser. Reading in one place matters: the board
buffer empties on each read, so if every browser read it directly they would steal
samples from each other.
"""
from __future__ import annotations

import asyncio
import contextlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .eeg_source import EEGSource

TICK_SECONDS = 0.04          # 25 updates per second: smooth to the eye, light on the network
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


async def pump(source: EEGSource, hub: Hub) -> None:
    while True:
        await asyncio.sleep(TICK_SECONDS)
        samples = source.read()
        if samples.shape[1] and hub.clients:
            hub.publish({"samples": samples.round(2).tolist()})


@asynccontextmanager
async def lifespan(app: FastAPI):
    source = EEGSource()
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
