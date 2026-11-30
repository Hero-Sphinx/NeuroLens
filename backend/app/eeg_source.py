"""EEG source: wraps a BrainFlow board and hands out only the EEG channels.

The synthetic board generates realistic EEG without any hardware. Because every
BrainFlow board shares one API, swapping the board ID is all it takes to read a
real headset (for example an OpenBCI Cyton) instead.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass

import numpy as np
from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams


# One BoardShim per board type for the whole process. BrainFlow's BoardShim destructor
# checks is_prepared(), which reports on ANY session of that board type, not on the object
# itself. So if an old, already-stopped BoardShim is garbage-collected while a newer session
# is running, it releases the newer session and the stream silently dies. Reusing a single
# object per board type means that can never happen.
_BOARDS: dict[int, BoardShim] = {}


@atexit.register
def _release_boards() -> None:
    """Release boards while Python is still fully running, so BoardShim's destructor
    doesn't print a harmless but noisy error during interpreter shutdown."""
    for board in _BOARDS.values():
        if board.is_prepared():
            board.release_session()
    _BOARDS.clear()


def _board_for(board_id: int) -> BoardShim:
    if board_id not in _BOARDS:
        _BOARDS[board_id] = BoardShim(board_id, BrainFlowInputParams())
    return _BOARDS[board_id]


@dataclass(frozen=True)
class SourceInfo:
    board: str
    sampling_rate: int          # samples per second, per channel
    channel_names: list[str]    # 10-20 system positions, e.g. "C3"


class EEGSource:
    """Start a board, then call read() repeatedly to get the samples that arrived since the last call."""

    def __init__(self, board_id: int = BoardIds.SYNTHETIC_BOARD.value) -> None:
        BoardShim.disable_board_logger()
        self.board_id = board_id
        self._board = _board_for(board_id)
        # The raw data has many rows (timestamps, motion sensors...). These are the EEG rows.
        self._eeg_rows = BoardShim.get_eeg_channels(board_id)
        self.info = SourceInfo(
            board=BoardIds(board_id).name,
            sampling_rate=BoardShim.get_sampling_rate(board_id),
            channel_names=BoardShim.get_eeg_names(board_id),
        )

    def start(self) -> None:
        self._board.prepare_session()
        self._board.start_stream()

    def stop(self) -> None:
        if self._board.is_prepared():
            self._board.stop_stream()
            self._board.release_session()

    def read(self) -> np.ndarray:
        """New EEG samples since the last read, shaped (channels, samples), in microvolts.

        get_board_data() empties BrainFlow's internal buffer, so each sample is returned once.
        """
        data = self._board.get_board_data()
        return data[self._eeg_rows]

    def marker(self) -> str | None:
        """A live headset doesn't know what the person is doing, so there is no label."""
        return None
