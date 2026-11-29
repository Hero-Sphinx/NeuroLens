import time

from fastapi.testclient import TestClient

from app.eeg_source import EEGSource
from app.main import app


def test_synthetic_board_streams_16_channels_at_250_hz():
    source = EEGSource()
    source.start()
    try:
        time.sleep(0.5)
        samples = source.read()
    finally:
        source.stop()
    assert source.info.sampling_rate == 250
    assert samples.shape[0] == 16 == len(source.info.channel_names)
    assert 80 <= samples.shape[1] <= 170          # about half a second of data


def test_read_returns_each_sample_once():
    source = EEGSource()
    source.start()
    try:
        time.sleep(0.3)
        first = source.read()
        second = source.read()                     # immediately after: nothing new yet
    finally:
        source.stop()
    assert first.shape[1] > 0
    assert second.shape[1] < first.shape[1]


def test_health_accepts_get_and_head():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.head("/health").status_code == 200


def test_info_describes_the_board():
    with TestClient(app) as client:
        info = client.get("/api/info").json()
    assert info["sampling_rate"] == 250
    assert "C3" in info["channels"] and "C4" in info["channels"]


def test_websocket_pushes_eeg_frames():
    with TestClient(app) as client, client.websocket_connect("/ws/eeg") as ws:
        frame = ws.receive_json()
    assert len(frame["samples"]) == 16
    assert len(frame["samples"][0]) > 0
