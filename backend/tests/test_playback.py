"""Playback tests use a fake clock and a tiny fake recording, so they run instantly and offline."""
import numpy as np
import pytest

from app.playback import DATA_DIR, MOTOR_CHANNELS, PlaybackSource, load_physionet

RATE = 10   # 10 samples per second keeps the numbers easy to check by hand


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make_source(clock: FakeClock) -> PlaybackSource:
    data = np.vstack([np.arange(40.0), -np.arange(40.0)])         # 2 channels, 4 seconds
    events = [(0, "rest"), (10, "left"), (20, "rest"), (30, "right")]
    return PlaybackSource(data, RATE, ["C3", "C4"], events, "fake", clock=clock)


def test_read_hands_out_samples_at_real_speed():
    clock = FakeClock()
    src = make_source(clock)
    src.start()
    assert src.read().shape == (2, 0)              # no time passed, nothing due
    clock.now += 1.5
    first = src.read()
    assert first.shape == (2, 15)                   # 1.5 s × 10 per second
    assert first[0].tolist() == list(range(15))     # in order, starting at the beginning
    clock.now += 0.5
    assert src.read()[0].tolist() == list(range(15, 20))   # carries on where it stopped


def test_playback_loops_at_the_end():
    clock = FakeClock()
    src = make_source(clock)
    src.start()
    clock.now += 4.2                                # 42 samples, but the recording has only 40
    assert src.read()[0].tolist()[-3:] == [39.0, 0.0, 1.0]


def test_marker_follows_what_the_person_was_doing():
    clock = FakeClock()
    src = make_source(clock)
    src.start()
    assert src.marker() is None                     # nothing played yet
    for seconds, expected in [(0.5, "rest"), (1.5, "left"), (2.5, "rest"), (3.5, "right"), (4.5, "rest")]:
        clock.now = 100.0 + seconds
        src.read()
        assert src.marker() == expected, seconds


def test_only_imagery_runs_are_accepted():
    with pytest.raises(ValueError):
        load_physionet(1, 3)                        # run 3 is real movement, not imagery


@pytest.mark.skipif(not (DATA_DIR / "MNE-eegbci-data").exists(), reason="PhysioNet data not downloaded")
def test_real_physionet_recording_loads():
    src = load_physionet(1, 4)
    assert src.info.sampling_rate == 160
    assert src.info.channel_names == MOTOR_CHANNELS
    assert src._data.shape[0] == 16
    assert 5 < np.abs(src._data).mean() < 200      # realistic EEG size, in microvolts
    assert {label for _, label in src._events} == {"rest", "left", "right"}
