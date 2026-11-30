"""Hand-area meter: how much mu + beta power at C3 and C4 changes from rest.

Imagining either hand makes BOTH sides quieter (often by about half), but the side
OPPOSITE the hand usually drops a bit more. The name for this drop is ERD:
event-related desynchronisation ("the cells stop humming together").

Single trials are noisy, so we also average each hand's trials. Noise cancels out
when you average, and the small left/right difference shows through.
"""
from __future__ import annotations

import numpy as np

from .dsp import band_power_uv2

MOTOR_BAND_HZ = (8.0, 30.0)   # mu + beta
BASELINE_WEIGHT = 0.1         # how fast the resting level follows new rest measurements
HANDS = ("left", "right")


class HandAreaMeter:
    def __init__(self, sampling_rate: int) -> None:
        self.sampling_rate = sampling_rate
        self.baseline: np.ndarray | None = None          # resting power at [C3, C4], µV²
        self._sums = {h: np.zeros(2) for h in HANDS}
        self._counts = {h: 0 for h in HANDS}

    def power(self, c3_c4: np.ndarray) -> np.ndarray:
        """mu + beta power (µV²) of a (2, samples) window holding C3 then C4."""
        return band_power_uv2(c3_c4, self.sampling_rate, MOTOR_BAND_HZ)

    def observe_rest(self, power: np.ndarray) -> None:
        """Feed a measurement taken while the person is resting: it updates the resting level."""
        if self.baseline is None:
            self.baseline = power.copy()
        else:
            self.baseline += BASELINE_WEIGHT * (power - self.baseline)

    def change(self, power: np.ndarray) -> np.ndarray | None:
        """Percent change from rest at [C3, C4]. -50 means half as much as at rest."""
        if self.baseline is None:
            return None
        return (power / self.baseline - 1) * 100

    def add_trial(self, hand: str, power: np.ndarray) -> None:
        """Remember one finished trial's change, for the per-hand averages."""
        change = self.change(power)
        if change is None or hand not in HANDS:
            return
        self._sums[hand] += change
        self._counts[hand] += 1

    def averages(self) -> dict:
        """Average change per hand so far, e.g. {"left": {"C3": -52.0, "C4": -59.0, "n": 8}, ...}."""
        out = {}
        for h in HANDS:
            n = self._counts[h]
            if n:
                c3, c4 = self._sums[h] / n
                out[h] = {"C3": round(float(c3), 1), "C4": round(float(c4), 1), "n": n}
        return out
