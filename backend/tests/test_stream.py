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


def test_websocket_sends_clean_signal_and_band_powers():
    with TestClient(app) as client, client.websocket_connect("/ws/eeg") as ws:
        frames = [ws.receive_json() for _ in range(60)]   # about 2.4 seconds
    bands = [f["bands"] for f in frames if "bands" in f]
    assert bands, "band powers should arrive a few times a second"
    assert set(bands[-1]) == {"delta", "theta", "alpha", "beta", "gamma"}
    assert abs(sum(bands[-1].values()) - 1) < 0.01
    # The high-pass filter centres every channel near zero (raw synthetic channels sit 10-190 µV off).
    # Look at a full second: one 40 ms chunk catches only part of a wave, so its mean isn't zero.
    last_second = [sum((f["samples"][c] for f in frames[-25:]), []) for c in range(16)]
    assert all(abs(sum(ch) / len(ch)) < 5 for ch in last_second)


def test_physionet_mode_streams_real_eeg_with_labels(monkeypatch):
    from app.playback import DATA_DIR
    if not (DATA_DIR / "MNE-eegbci-data").exists():
        import pytest
        pytest.skip("PhysioNet data not downloaded")
    monkeypatch.setenv("NEUROLENS_SOURCE", "physionet")
    with TestClient(app) as client:
        info = client.get("/api/info").json()
        with client.websocket_connect("/ws/eeg") as ws:
            frame = ws.receive_json()
    assert info["sampling_rate"] == 160 and "C3" in info["channels"]
    assert info["board"].startswith("PhysioNet")
    assert frame["marker"] in {"rest", "left", "right"}


def test_benchmark_reads_the_cross_volunteer_average(tmp_path):
    from app.main import load_benchmark
    f = tmp_path / "results.json"
    f.write_text('{"volunteers": [1, 10], "mean_test_accuracy": 0.66, "per_volunteer": []}')
    assert load_benchmark(f) == {"volunteers": [1, 10], "mean_test_accuracy": 0.66}


def test_benchmark_is_none_when_missing_or_broken(tmp_path):
    from app.main import load_benchmark
    assert load_benchmark(tmp_path / "nope.json") is None
    (tmp_path / "bad.json").write_text("{not json")
    assert load_benchmark(tmp_path / "bad.json") is None


def test_decoder_api_shows_the_live_score_next_to_the_average(monkeypatch):
    from app.playback import DATA_DIR
    if not (DATA_DIR / "MNE-eegbci-data").exists():
        import pytest
        pytest.skip("PhysioNet data not downloaded")
    monkeypatch.setenv("NEUROLENS_SOURCE", "physionet")
    with TestClient(app) as client:
        d = client.get("/api/decoder").json()
    assert d["enabled"] and d["subject"] == 7
    assert d["benchmark"]["volunteers"] == [1, 10]
    assert 0.5 < d["benchmark"]["mean_test_accuracy"] < d["test_accuracy"]


def test_physionet_mode_streams_blink_free_and_raw_eeg(monkeypatch):
    from app.playback import DATA_DIR
    if not (DATA_DIR / "MNE-eegbci-data").exists():
        import pytest
        pytest.skip("PhysioNet data not downloaded")
    monkeypatch.setenv("NEUROLENS_SOURCE", "physionet")
    with TestClient(app) as client:
        b = client.get("/api/blinks").json()
        with client.websocket_connect("/ws/eeg") as ws:
            frame = ws.receive_json()
    assert b["enabled"] and b["match"] > 0.65            # volunteer 7 has a clear blink component
    assert len(frame["raw"]) == len(frame["samples"]) == 16
    assert isinstance(frame["blinks"], int)


def test_synthetic_mode_has_no_blink_removal():
    with TestClient(app) as client:
        assert client.get("/api/blinks").json() == {"enabled": False}
        with client.websocket_connect("/ws/eeg") as ws:
            frame = ws.receive_json()
    assert "raw" not in frame


def test_info_includes_head_map_positions():
    with TestClient(app) as client:
        info = client.get("/api/info").json()
    assert set(info["positions"]) == set(info["channels"])       # every synthetic electrode is placed


def test_electrode_close_up_has_a_spectrum_and_bands():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/eeg") as ws:
            for _ in range(40):                                   # about 1.6 s of frames, enough data
                ws.receive_json()
        d = client.get("/api/electrode/C3").json()
        missing = client.get("/api/electrode/XX")
    assert d["side"] == "left" and "RIGHT hand" in d["area"]
    assert d["ready"] and len(d["freqs"]) == len(d["psd"]) > 30
    assert abs(sum(d["bands"].values()) - 1) < 1e-3
    assert d["peak_hz"] is None or 4 <= d["peak_hz"] <= 40
    assert missing.status_code == 404 and "error" in missing.json()


def test_frames_carry_band_shares_per_electrode():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/eeg") as ws:
            frames = [ws.receive_json() for _ in range(40)]
    per = next(f["channel_bands"] for f in frames if "channel_bands" in f)
    assert set(per) == {"delta", "theta", "alpha", "beta", "gamma"}
    assert len(per["alpha"]) == 16
