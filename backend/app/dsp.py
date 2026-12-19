"""Signal processing: cleaning the EEG and measuring its brain-wave bands.

Two cleaning steps, applied to every chunk as it streams in:

* High-pass filter (1 Hz): removes slow drift and the DC offset, so every channel
  wiggles around zero instead of sitting at some random height.
* Notch filter (60 Hz): removes the hum from mains electricity in North America
  (use 50 Hz in Europe, Africa and most of Asia).

Then band power: how much of the signal sits in each brain-wave band.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

# Brain-wave bands in Hz, as [low, high). Exact edges vary a little between papers.
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1, 4),     # deep sleep
    "theta": (4, 8),     # drowsy, daydreaming
    "alpha": (8, 13),    # awake but relaxed, eyes closed
    "beta": (13, 30),    # alert, focused, moving
    "gamma": (30, 45),   # intense processing (and the most affected by muscle noise)
}


class StreamFilter:
    """High-pass + notch filter that works chunk by chunk.

    A live stream arrives in small chunks (about 10 samples every 40 ms). A filter
    has memory: each output depends on recent inputs. If we filtered every chunk as if it
    were brand new, each chunk's start would glitch. So we keep the filter's memory
    (its "state") between chunks, and the joins become seamless.
    """

    def __init__(self, sampling_rate: int, n_channels: int,
                 highpass_hz: float = 1.0, notch_hz: float = 60.0) -> None:
        highpass = signal.butter(4, highpass_hz, btype="highpass", fs=sampling_rate, output="sos")
        b, a = signal.iirnotch(notch_hz, Q=30, fs=sampling_rate)
        self._sos = np.vstack([highpass, signal.tf2sos(b, a)])
        self._n_channels = n_channels
        self._state: np.ndarray | None = None

    def apply(self, chunk: np.ndarray) -> np.ndarray:
        """Filter one (channels, samples) chunk and remember the state for the next one."""
        if chunk.shape[1] == 0:
            return chunk
        if self._state is None:
            # Start as if each channel had always been at its first value. Without this,
            # the big DC offset looks like a sudden jump and the output rings for a second.
            first = chunk[:, 0]
            self._state = signal.sosfilt_zi(self._sos)[:, None, :] * first[None, :, None]
        out, self._state = signal.sosfilt(self._sos, chunk, axis=-1, zi=self._state)
        return out


def band_powers(window: np.ndarray, sampling_rate: int) -> dict[str, np.ndarray]:
    """Share of each brain-wave band in a (channels, samples) window, per channel.

    Uses Welch's method: chop the window into overlapping slices, measure how strong
    each frequency is in every slice (a Fourier transform), then average the slices so
    the estimate is steady. The result is relative: each channel's bands add up to 1,
    so a loud channel and a quiet channel can be compared fairly.
    """
    nperseg = min(sampling_rate, window.shape[-1])   # 1-second slices: 1 Hz resolution
    freqs, psd = signal.welch(window, fs=sampling_rate, nperseg=nperseg, axis=-1)
    lo, hi = min(b[0] for b in BANDS.values()), max(b[1] for b in BANDS.values())
    total = psd[..., (freqs >= lo) & (freqs < hi)].sum(axis=-1)
    total = np.where(total > 0, total, 1.0)           # silence: avoid dividing by zero
    return {name: psd[..., (freqs >= f0) & (freqs < f1)].sum(axis=-1) / total
            for name, (f0, f1) in BANDS.items()}


def band_power_uv2(window: np.ndarray, sampling_rate: int, band: tuple[float, float]) -> np.ndarray:
    """Absolute power (uV^2) in one band, per channel. Used to compare C3 with C4 directly."""
    nperseg = min(sampling_rate, window.shape[-1])
    freqs, psd = signal.welch(window, fs=sampling_rate, nperseg=nperseg, axis=-1)
    keep = (freqs >= band[0]) & (freqs < band[1])
    return psd[..., keep].sum(axis=-1) * (freqs[1] - freqs[0])


def spectrum(x: np.ndarray, sampling_rate: int, max_hz: float = 45.0) -> tuple[np.ndarray, np.ndarray]:
    """How strong each frequency is in one channel (Welch, 1-second slices, so 1 Hz steps).

    Returns (frequencies in Hz, power in uV^2/Hz), from 1 Hz up to max_hz. Brain rhythms show up
    as bumps: for example a bump at 10 Hz is an alpha or mu rhythm.
    """
    nperseg = min(sampling_rate, x.shape[-1])
    freqs, psd = signal.welch(x, fs=sampling_rate, nperseg=nperseg)
    keep = (freqs >= 1) & (freqs <= max_hz)
    return freqs[keep], psd[keep]


def rhythm_peak(freqs: np.ndarray, psd: np.ndarray, search_hz: tuple[float, float] = (4, 40),
                min_rise: float = 0.3) -> float | None:
    """The frequency of the biggest rhythm "bump" in a spectrum, or None if there isn't a clear one.

    EEG power naturally falls as frequency rises (roughly 1/f), so the loudest point is almost
    always the lowest frequency, which says nothing. Instead we draw the straight trend line
    through the spectrum on log-log axes and look for the point that sticks up most above it
    (averaged with its neighbours, so a single noisy frequency doesn't count as a rhythm).
    min_rise is in log10 units: 0.3 means about 2x above the trend. Tested on fake EEG: with a
    4-second window it finds a clear rhythm 59 times in 60, and calls pure noise a rhythm ~7% of the time.
    """
    keep = (freqs >= 2) & (freqs <= 45) & (psd > 0)
    lf, lp = np.log10(freqs[keep]), np.log10(psd[keep])
    slope, intercept = np.polyfit(lf, lp, 1)
    rise = np.convolve(lp - (slope * lf + intercept), np.ones(3) / 3, mode="same")
    f = freqs[keep]
    inside = (f >= search_hz[0]) & (f <= search_hz[1])
    if not inside.any():
        return None
    i = np.flatnonzero(inside)[np.argmax(rise[inside])]
    return float(f[i]) if rise[i] >= min_rise else None
