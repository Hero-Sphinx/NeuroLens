"""Blink removal tests on fake EEG where we KNOW where the blinks are.

Fake recording: 16 electrodes of brain-like noise, plus a 10 Hz "mu" rhythm on one electrode,
plus blinks (big slow bumps) that are loudest at the front and fade towards the back,
like real blinks. The fake Fp1/Fp2 "blink microphone" hears the blinks loudly.
"""
import numpy as np
import pytest

from app.blinks import BlinkRemover

RATE = 160
N_CH = 16
SECONDS = 120


def blink_train(n: int, rng, every_s: float = 4.0) -> tuple[np.ndarray, list[int]]:
    """A 0.3 s bump of 150 µV every few seconds (with some jitter). Returns the wave and blink starts."""
    wave = np.zeros(n)
    bump = 150 * np.hanning(int(0.3 * RATE))
    starts = []
    t = int(RATE)
    while t + bump.size < n:
        wave[t:t + bump.size] += bump
        starts.append(t)
        t += int((every_s + rng.uniform(-1, 1)) * RATE)
    return wave, starts


def fake_recording(seed: int, with_blinks: bool = True):
    rng = np.random.default_rng(seed)
    n = SECONDS * RATE
    t = np.arange(n) / RATE
    brain = rng.laplace(scale=8, size=(N_CH, n))            # independent brain-like noise per electrode
    brain[5] += 15 * np.sin(2 * np.pi * 10 * t)               # electrode 5 = "C3", with a mu rhythm
    blink, starts = blink_train(n, rng) if with_blinks else (np.zeros(n), [])
    spread = np.linspace(1.0, 0.05, N_CH)                     # front electrodes feel blinks most
    eeg = brain + np.outer(spread, blink)
    frontal = 3 * blink + rng.normal(scale=10, size=n)        # the Fp1/Fp2 "blink microphone"
    return eeg, frontal, blink, starts


@pytest.fixture(scope="module")
def fitted():
    eeg, frontal, _, _ = fake_recording(seed=0)
    return BlinkRemover(RATE).fit(eeg, frontal)


def test_finds_the_blink_voice(fitted):
    assert fitted.report.found and fitted.report.match > 0.9


def test_removes_blinks_from_fresh_data(fitted):
    eeg, _, blink, _ = fake_recording(seed=1)                 # a recording it was NOT fitted on
    clean = fitted.apply(eeg)
    front = 0                                                 # the most blink-affected electrode
    before = abs(np.corrcoef(eeg[front], blink)[0, 1])
    after = abs(np.corrcoef(clean[front], blink)[0, 1])
    assert before > 0.9 and after < 0.1


def test_keeps_the_brain_rhythm(fitted):
    eeg, _, _, _ = fake_recording(seed=1)
    clean = fitted.apply(eeg)
    t = np.arange(eeg.shape[1]) / RATE
    mu = np.sin(2 * np.pi * 10 * t)
    amp = lambda x: 2 * abs(np.dot(x, np.exp(-2j * np.pi * 10 * t))) / x.size   # size of the 10 Hz wave
    assert amp(clean[5]) == pytest.approx(amp(eeg[5]), rel=0.1)
    assert amp(clean[5]) == pytest.approx(15, rel=0.15)
    assert np.corrcoef(clean[5], mu)[0, 1] > 0.6


def test_chunk_by_chunk_equals_all_at_once(fitted):
    eeg, _, _, _ = fake_recording(seed=2)
    whole = fitted.apply(eeg)
    chunks = np.hstack([fitted.apply(eeg[:, i:i + 7]) for i in range(0, eeg.shape[1], 7)])
    assert np.allclose(whole, chunks)


def test_counts_each_blink_once():
    eeg, frontal, _, _ = fake_recording(seed=0)
    remover = BlinkRemover(RATE).fit(eeg, frontal)
    test, _, _, starts = fake_recording(seed=3)
    counted = sum(remover.blink_in(test[:, i:i + 6]) for i in range(0, test.shape[1], 6))
    assert counted == pytest.approx(len(starts), abs=2)


def test_removes_nothing_when_no_component_matches_the_forehead():
    eeg, _, _, _ = fake_recording(seed=0, with_blinks=False)
    unrelated = np.random.default_rng(9).normal(size=eeg.shape[1])
    remover = BlinkRemover(RATE).fit(eeg, unrelated)
    assert not remover.report.found
    assert np.array_equal(remover.apply(eeg), eeg)            # untouched: never delete brain signal on a guess
    assert remover.blink_in(eeg[:, :6]) is False
