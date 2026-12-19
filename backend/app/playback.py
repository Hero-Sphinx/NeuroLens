"""Replay a real EEG recording as if it were streaming live.

PlaybackSource has the same shape as EEGSource (info, start, stop, read), so the rest of
NeuroLens can't tell a recording from a headset. It also knows what the person was doing
at each moment (resting, imagining the left hand, imagining the right hand), which a live
headset can't tell us, and which is what a BCI learns from.

The recordings come from the PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB):
109 volunteers, 64 electrodes, 160 samples per second, recorded with BCI2000.
https://physionet.org/content/eegmmidb/1.0.0/
"""
from __future__ import annotations

import bisect
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .eeg_source import SourceInfo

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Runs where the volunteer only IMAGINED opening and closing the left or right fist.
IMAGERY_RUNS = (4, 8, 12)
LABELS = {"T0": "rest", "T1": "left", "T2": "right"}   # meaning of the markers in those runs

# 16 of the 64 electrodes, centred on the motor cortex (C3 = right hand, C4 = left hand).
MOTOR_CHANNELS = ["Fz", "FC3", "FCz", "FC4", "C5", "C3", "C1", "Cz",
                  "C2", "C4", "C6", "CP3", "CPz", "CP4", "Pz", "Oz"]


class PlaybackSource:
    """Plays (channels, samples) data at its real speed, looping at the end."""

    def __init__(self, data_uv: np.ndarray, sampling_rate: int, channel_names: list[str],
                 events: list[tuple[int, str]], name: str,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._data = data_uv
        self._events = sorted(events)                # (start sample, label)
        self._event_starts = [s for s, _ in self._events]
        self._clock = clock
        self._t0: float | None = None
        self._sent = 0                                # samples handed out so far
        self.info = SourceInfo(board=name, sampling_rate=sampling_rate, channel_names=channel_names)

    def start(self) -> None:
        self._t0 = self._clock()
        self._sent = 0

    def stop(self) -> None:
        self._t0 = None

    def read(self) -> np.ndarray:
        """Every sample whose time has come since the last read: the clock decides, like a real device."""
        if self._t0 is None:
            return self._data[:, :0]
        due = int((self._clock() - self._t0) * self.info.sampling_rate)
        positions = np.arange(self._sent, due) % self._data.shape[1]   # wrap around: loop forever
        self._sent = due
        return self._data[:, positions]

    def marker(self) -> str | None:
        """What the person was doing at the most recent sample handed out."""
        if not self._events or self._sent == 0:
            return None
        pos = (self._sent - 1) % self._data.shape[1]
        i = bisect.bisect_right(self._event_starts, pos) - 1
        return self._events[i][1] if i >= 0 else None


def _open_raw(subject: int, run: int):
    """Download (first time only, about 2.5 MB) and open one imagery recording, all 64 electrodes."""
    if run not in IMAGERY_RUNS:
        raise ValueError(f"run {run} is not a left/right imagery run; use one of {IMAGERY_RUNS}")
    import mne                                        # heavy import, only needed in playback mode
    from mne.datasets import eegbci

    mne.set_log_level("WARNING")
    DATA_DIR.mkdir(exist_ok=True)
    [path] = eegbci.load_data(subject, [run], path=DATA_DIR, update_path=False)
    raw = mne.io.read_raw_edf(path, preload=True)
    eegbci.standardize(raw)                           # "C3.." in the file becomes "C3"
    return raw


def load_channels(subject: int, run: int, channels: list[str]) -> tuple[np.ndarray, int]:
    """Just the data, in µV, for the given electrodes, in that order."""
    raw = _open_raw(subject, run)
    return raw.get_data(picks=channels) * 1e6, int(raw.info["sfreq"])


def load_physionet(subject: int = 1, run: int = 4) -> PlaybackSource:
    """Open one imagery recording as a stream of the 16 motor-area electrodes."""
    raw = _open_raw(subject, run)
    raw.pick(MOTOR_CHANNELS)
    rate = int(raw.info["sfreq"])
    events = [(int(round(a["onset"] * rate)), LABELS[a["description"]]) for a in raw.annotations]
    return PlaybackSource(
        data_uv=raw.get_data() * 1e6,                 # MNE works in volts; we show microvolts
        sampling_rate=rate,
        channel_names=list(raw.ch_names),
        events=events,
        name=f"PhysioNet EEGMMIDB · volunteer {subject} · run {run}",
    )
