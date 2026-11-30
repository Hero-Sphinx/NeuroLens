"""Signal-processing tests use made-up signals whose answer we already know.

If we feed in a pure 10 Hz wave, we know exactly what should come out,
so we can prove the maths is right, not just that it looks right.
"""
import numpy as np

from app.dsp import StreamFilter, band_powers

FS = 250                      # samples per second, same as the synthetic board
t = np.arange(FS * 4) / FS    # 4 seconds of time stamps


def sine(freq_hz: float, amplitude: float = 1.0) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * freq_hz * t)


def settled(x: np.ndarray) -> np.ndarray:
    """Skip the first second, while the filter is still warming up."""
    return x[..., FS:]


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(settled(x))))


def test_highpass_removes_dc_offset_but_keeps_the_brain_wave():
    raw = 500 + sine(10, 20)                      # a 20 µV alpha wave sitting on a 500 µV offset
    clean = StreamFilter(FS, 1).apply(raw[None, :])[0]
    assert abs(settled(clean).mean()) < 0.5       # offset gone: centred on zero
    assert 18 < peak(clean) < 21                  # the 10 Hz wave survives at full size


def test_notch_removes_60_hz_mains_hum():
    hum = StreamFilter(FS, 1).apply(sine(60, 50)[None, :])[0]
    assert peak(hum) < 1                          # 50 µV of hum squashed to under 1 µV


def test_filtering_in_chunks_matches_filtering_all_at_once():
    raw = np.vstack([300 + sine(10, 20) + sine(60, 30), -200 + sine(20, 10)])
    whole = StreamFilter(FS, 2).apply(raw)
    streaming = StreamFilter(FS, 2)
    pieces = [streaming.apply(raw[:, i:i + 10]) for i in range(0, raw.shape[1], 10)]
    assert np.allclose(np.hstack(pieces), whole)  # no glitches at the chunk joins


def strongest_band(x: np.ndarray) -> str:
    powers = band_powers(x[None, :], FS)
    return max(powers, key=lambda name: powers[name][0])


def test_each_pure_wave_lands_in_its_own_band():
    assert strongest_band(sine(2)) == "delta"
    assert strongest_band(sine(6)) == "theta"
    assert strongest_band(sine(10)) == "alpha"
    assert strongest_band(sine(20)) == "beta"
    assert strongest_band(sine(40)) == "gamma"


def test_band_shares_add_up_to_one_per_channel():
    window = np.vstack([sine(10) + sine(20), sine(6) + 0.1 * np.random.default_rng(0).normal(size=t.size)])
    total = sum(band_powers(window, FS).values())
    assert np.allclose(total, 1.0)


def test_closing_your_eyes_shows_up_as_more_alpha():
    """The classic first EEG experiment, faked: eyes closed adds a strong 10 Hz rhythm."""
    noise = np.random.default_rng(1).normal(scale=5, size=t.size)
    eyes_open = noise + sine(20, 5)
    eyes_closed = noise + sine(20, 5) + sine(10, 25)
    alpha_open = band_powers(eyes_open[None, :], FS)["alpha"][0]
    alpha_closed = band_powers(eyes_closed[None, :], FS)["alpha"][0]
    assert alpha_closed > 2 * alpha_open
