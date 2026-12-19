"""NeuroLens backend: streams live EEG to browsers over a WebSocket.

One background task reads the board every 40 ms (25 times a second) and broadcasts
the new samples to every connected browser. Reading in one place matters: the board
buffer empties on each read, so if every browser read it directly they would steal
samples from each other.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import numpy as np

from .blinks import BlinkRemover, calibrate_for_subject
from .decoder import TEST_RUN, Decoder, TrialReferee, train_for_subject
from .dsp import BANDS, StreamFilter, band_powers, rhythm_peak, spectrum
from .eeg_source import EEGSource
from .electrodes import describe, positions, side
from .hand_areas import HANDS, HandAreaMeter
from .playback import PlaybackSource, load_physionet

TICK_SECONDS = 0.04          # 25 updates per second: smooth to the eye, light on the network
BAND_WINDOW_SECONDS = 2      # band power looks at the last 2 seconds of clean signal
CLOSEUP_SECONDS = 4          # the electrode close-up looks at 4 s: a steadier spectrum than 2 s
BAND_EVERY_TICKS = 6         # ...and is re-measured about 4 times a second
VIEWER_DIR = Path(__file__).resolve().parents[2] / "viewer"
BENCHMARK_FILE = Path(__file__).resolve().parents[2] / "docs" / "decoder-results.json"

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


def make_blink_remover(source: EEGSource | PlaybackSource) -> BlinkRemover | None:
    """Recordings get blink removal calibrated on the same volunteer's other runs.
    The synthetic board has no blinks, and a live headset would need its own calibration."""
    if not isinstance(source, PlaybackSource) or os.environ.get("NEUROLENS_BLINKS", "on") == "off":
        return None
    return calibrate_for_subject(int(os.environ.get("NEUROLENS_SUBJECT", DEFAULT_SUBJECT)),
                                 source.info.sampling_rate)


def load_benchmark(path: Path = BENCHMARK_FILE) -> dict | None:
    """The cross-volunteer average written by app.evaluate, so the viewer can show the live
    volunteer's score next to a typical one (one strong volunteer is not the whole story)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"volunteers": data["volunteers"], "mean_test_accuracy": data["mean_test_accuracy"]}
    except (OSError, ValueError, KeyError):
        return None


class Hub:
    """Fans one stream of EEG frames out to every connected browser."""

    def __init__(self) -> None:
        self.clients: set[asyncio.Queue] = set()
        self.latest: np.ndarray | None = None   # the last few seconds of what people see, for close-ups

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


async def pump(source: EEGSource | PlaybackSource, hub: Hub, decoder: Decoder | None = None,
               blinks: BlinkRemover | None = None) -> None:
    """Read, clean, measure, guess, broadcast. Filtering happens even with no viewers,
    so the filter's memory stays continuous when someone connects.

    Blink removal cleans what people SEE (traces, bands, the C3/C4 meter). The decoder keeps
    the signal it was trained on: removing blinks didn't change its accuracy (65% vs 67% over
    volunteers 1-10, within noise), because blinks are slower than the 8-30 Hz it listens to."""
    blinks = blinks if blinks and blinks.report.found else None
    blink_count = 0
    rate, names = source.info.sampling_rate, source.info.channel_names
    n = len(names)
    c3, c4 = (names.index(ch) if ch in names else None for ch in ("C3", "C4"))
    clean = StreamFilter(rate, n)
    referee = TrialReferee(decoder) if decoder else None
    meter = HandAreaMeter(rate) if c3 is not None and c4 is not None else None
    window = np.zeros((n, 0))             # what people see: filtered, and blink-free if available
    decoder_window = np.zeros((n, 0))     # what the decoder sees: filtered only
    closeup = np.zeros((n, 0))            # a longer copy of what people see, for the electrode close-up
    tick = 0
    cue, cue_age, cue_counted = None, 0, False   # what the person is doing, for how many samples
    while True:
        await asyncio.sleep(TICK_SECONDS)
        samples = source.read()
        if not samples.shape[1]:
            continue
        filtered = clean.apply(samples)
        shown = blinks.apply(filtered) if blinks else filtered
        new_blink = bool(blinks and blinks.blink_in(filtered))
        blink_count += new_blink
        window = np.hstack([window, shown])[:, -rate * BAND_WINDOW_SECONDS:]
        closeup = np.hstack([closeup, shown])[:, -rate * CLOSEUP_SECONDS:]
        hub.latest = closeup
        decoder_window = np.hstack([decoder_window, filtered])[:, -rate * BAND_WINDOW_SECONDS:]
        tick += 1
        marker = source.marker()
        verdict = referee.update(marker, samples.shape[1], decoder_window) if referee else None
        if marker != cue:
            cue, cue_age, cue_counted = marker, 0, False
        cue_age += samples.shape[1]
        band_tick = tick % BAND_EVERY_TICKS == 0 and window.shape[1] >= rate
        full_window = window.shape[1] >= rate * BAND_WINDOW_SECONDS
        motor_power = meter.power(window[[c3, c4]]) if meter and (band_tick or not cue_counted) else None
        if meter and full_window and cue_age >= rate * BAND_WINDOW_SECONDS:
            # The whole 2-second window now lies inside this cue.
            if cue == "rest" and band_tick:
                meter.observe_rest(motor_power)
            elif cue in HANDS and not cue_counted and cue_age >= rate * 2.5:
                meter.add_trial(cue, meter.power(window[[c3, c4], -rate * BAND_WINDOW_SECONDS:]))
                cue_counted = True
        if not hub.clients:
            continue
        frame: dict = {"samples": shown.round(2).tolist()}
        if blinks:                                # both versions, so the viewer can switch between them
            frame["raw"] = filtered.round(2).tolist()
            frame["blinks"] = blink_count
            if new_blink:
                frame["blink"] = True
        if marker is not None:
            frame["marker"] = marker              # rest / left / right, recordings only
        if verdict:
            frame["trial"] = verdict
            frame["score"] = {"correct": referee.correct, "total": referee.total, "recent": referee.recent}
        if band_tick:
            # Average over all channels: one simple "brain state" summary for the bars.
            shares = band_powers(window, rate)
            frame["bands"] = {k: round(float(v.mean()), 4) for k, v in shares.items()}
            frame["channel_bands"] = {k: v.round(4).tolist() for k, v in shares.items()}   # per electrode
            if meter:
                frame["motor"] = {"C3": round(float(motor_power[0]), 2), "C4": round(float(motor_power[1]), 2)}
                change = meter.change(motor_power)
                if change is not None:                 # recordings only: needs rest periods to compare with
                    frame["motor"]["change"] = {"C3": round(float(change[0]), 1), "C4": round(float(change[1]), 1)}
                    frame["motor"]["averages"] = meter.averages()
            if referee and decoder_window.shape[1] >= referee.trial_samples:
                g = decoder.guess(decoder_window[:, -referee.trial_samples:])
                frame["guess"] = {"label": g.label, "confidence": g.confidence}
        hub.publish(frame)


@asynccontextmanager
async def lifespan(app: FastAPI):
    source = make_source()
    decoder = make_decoder(source)
    blinks = make_blink_remover(source)
    source.start()
    hub = Hub()
    app.state.source, app.state.hub, app.state.decoder = source, hub, decoder
    app.state.blinks = blinks
    app.state.positions = positions(source.info.channel_names)
    task = asyncio.create_task(pump(source, hub, decoder, blinks))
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
            "subject": int(os.environ.get("NEUROLENS_SUBJECT", DEFAULT_SUBJECT)),
            "cv_accuracy": round(d.cv_accuracy, 3), "test_accuracy": round(d.test_accuracy, 3),
            "benchmark": load_benchmark()}


@app.get("/api/blinks")
async def blinks_info() -> dict:
    b: BlinkRemover | None = app.state.blinks
    if b is None:
        return {"enabled": False}
    return {"enabled": b.report.found, "match": b.report.match, "method": "ICA (FastICA), 16 components",
            "calibration_runs": [8, 12], "reference": "Fp1/Fp2 average"}


@app.get("/api/info")
async def info() -> dict:
    i = app.state.source.info
    return {"board": i.board, "sampling_rate": i.sampling_rate, "channels": i.channel_names,
            "positions": app.state.positions}


@app.get("/api/electrode/{name}")
async def electrode(name: str) -> JSONResponse:
    """Close-up of one electrode: where it is, and its frequency spectrum over the last 4 seconds."""
    names = app.state.source.info.channel_names
    if name not in names:
        return JSONResponse({"error": f"unknown electrode {name!r}"}, status_code=404)
    out = {"name": name, "side": side(name), "area": describe(name),
           "position": app.state.positions.get(name)}
    window = app.state.hub.latest
    rate = app.state.source.info.sampling_rate
    if window is None or window.shape[1] < rate:
        return JSONResponse({**out, "ready": False})
    x = window[names.index(name)]
    freqs, psd = spectrum(x, rate)
    shares = band_powers(x[None, :], rate)
    return JSONResponse({**out, "ready": True,
                         "freqs": freqs.round(2).tolist(), "psd": psd.round(4).tolist(),
                         "bands": {k: round(float(v[0]), 4) for k, v in shares.items()},
                         "band_edges": BANDS, "peak_hz": rhythm_peak(freqs, psd),
                         "rms_uv": round(float(np.sqrt(np.mean(x ** 2))), 2)})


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
