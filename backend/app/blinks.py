"""Blink removal with ICA (Independent Component Analysis).

The problem: every blink makes a big, slow wave (a few hundred µV, about 0.3 s long).
The eye is like a small battery, and when the eyelid moves over it the electrodes near
the forehead feel it strongly, and electrodes further back feel a weaker copy.
Blinks are much louder than brain waves, so they hide them and inflate the slow (delta) band.

The idea, like un-mixing voices at a party: each electrode hears a MIX of sources
(brain areas, the eyes, muscles). ICA learns how to un-mix the 16 electrode signals
into 16 independent "voices". One of those voices is the blinks. We find it, silence
it, and mix everything back together.

Which voice is the blinks? The forehead electrodes Fp1 and Fp2 sit right above the eyes,
so they act as a "blink microphone". The voice that rises and falls with them is the
blink voice. We only use Fp1/Fp2 during calibration; they are not streamed.

Calibrate once, then apply live: ICA is fitted on the volunteer's OTHER recordings
(runs 8 and 12), and the result is just a fixed 16x16 matrix. Multiplying each incoming
chunk by that matrix is instant, so it works sample by sample on a live stream.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_MATCH = 0.65         # the blink voice must follow Fp1/Fp2 at least this closely (correlation),
                         # otherwise we'd risk deleting brain signal, so we remove nothing
BLINK_THRESHOLD = 5.0    # a "blink" is when the blink voice goes over 5x its typical size
BLINK_HALF_HEIGHT = 0.5  # and over half the height of a typical blink (EEG noise has big spikes too)...
COOLDOWN_SECONDS = 0.5   # ...and one blink is counted once, not once per chunk
CALIBRATION_RUNS = (8, 12)
FRONTAL = ("Fp1", "Fp2")


@dataclass
class BlinkReport:
    found: bool
    match: float              # how closely the blink voice follows Fp1/Fp2 (0 to 1)
    component: int | None


class BlinkRemover:
    """Learns the blink voice once (fit), then removes it from any chunk (apply)."""

    def __init__(self, sampling_rate: int = 160) -> None:
        self._cooldown = int(COOLDOWN_SECONDS * sampling_rate)
        self._since_blink = self._cooldown
        self.report = BlinkReport(found=False, match=0.0, component=None)
        self._remove: np.ndarray | None = None   # (channels, channels): the blink part of each electrode
        self._unmix_row: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._threshold: float = np.inf
        self._resting: float = 0.0               # the blink voice's usual level between blinks

    def fit(self, eeg_uv: np.ndarray, frontal_uv: np.ndarray, seed: int = 0) -> "BlinkRemover":
        """eeg_uv: (channels, samples), already filtered like the stream.
        frontal_uv: (samples,), the Fp1/Fp2 average, filtered the same way."""
        from sklearn.decomposition import FastICA

        ica = FastICA(n_components=eeg_uv.shape[0], whiten="unit-variance",
                      random_state=seed, max_iter=1000)
        voices = ica.fit_transform(eeg_uv.T).T                     # (components, samples)
        match = np.array([abs(np.corrcoef(v, frontal_uv)[0, 1]) for v in voices])
        k = int(np.argmax(match))
        self.report = BlinkReport(found=bool(match[k] >= MIN_MATCH), match=round(float(match[k]), 3),
                                  component=k if match[k] >= MIN_MATCH else None)
        if self.report.found:
            # Blink part of the electrodes = (how the blink voice spreads to each electrode)
            #                                x (how to pull the blink voice out of the electrodes).
            self._remove = np.outer(ica.mixing_[:, k], ica.components_[k])
            self._unmix_row = ica.components_[k]
            self._mean = ica.mean_[:, None]
            # Median-based, so the (rare, huge) blinks themselves don't inflate "typical".
            self._resting = float(np.median(voices[k]))
            size = np.abs(voices[k] - self._resting)
            typical = float(np.median(size)) or 1.0
            blink_height = float(np.percentile(size, 99.5))       # blinks are the loudest ~1% of the voice
            self._threshold = max(BLINK_THRESHOLD * typical, BLINK_HALF_HEIGHT * blink_height)
        return self

    def apply(self, chunk_uv: np.ndarray) -> np.ndarray:
        """Remove the blink voice from a (channels, samples) chunk. Works on any chunk size."""
        if self._remove is None:
            return chunk_uv
        return chunk_uv - self._remove @ (chunk_uv - self._mean)

    def blink_in(self, chunk_uv: np.ndarray) -> bool:
        """True if a NEW blink starts in this chunk (the blink voice is unusually loud,
        and the last blink was at least half a second ago). Call it on every chunk, in order."""
        if self._unmix_row is None or not chunk_uv.shape[1]:
            return False
        voice = np.abs(self._unmix_row @ (chunk_uv - self._mean) - self._resting)
        loud = np.flatnonzero(voice > self._threshold)
        new = loud.size > 0 and self._since_blink + loud[0] >= self._cooldown
        if loud.size:
            self._since_blink = chunk_uv.shape[1] - 1 - loud[-1]
        else:
            self._since_blink += chunk_uv.shape[1]
        return bool(new)


def calibrate_for_subject(subject: int, sampling_rate: int = 160) -> BlinkRemover:
    """Fit on the volunteer's runs 8 and 12, filtered exactly like the live stream."""
    from .dsp import StreamFilter
    from .playback import MOTOR_CHANNELS, load_channels

    eeg, frontal = [], []
    for run in CALIBRATION_RUNS:
        data, rate = load_channels(subject, run, MOTOR_CHANNELS + list(FRONTAL))
        filtered = StreamFilter(rate, data.shape[0]).apply(data)
        eeg.append(filtered[:len(MOTOR_CHANNELS)])
        frontal.append(filtered[len(MOTOR_CHANNELS):].mean(axis=0))
    return BlinkRemover(rate).fit(np.hstack(eeg), np.concatenate(frontal))
