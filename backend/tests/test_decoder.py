"""Decoder tests. The fake data copies the real effect: imagining a hand quietens the
8-30 Hz rhythm on the OPPOSITE side (left hand -> C4 quieter, right hand -> C3 quieter)."""
import numpy as np
import pytest

from app.decoder import Decoder, TrialReferee, cut_trials
from app.dsp import band_power_uv2
from app.playback import DATA_DIR

RATE = 160
T = np.arange(2 * RATE) / RATE        # one 2-second trial


def fake_trial(hand: str, rng) -> np.ndarray:
    """2 channels (C3, C4) of noise plus a 10 Hz mu rhythm that drops on the opposite side."""
    c3_mu, c4_mu = (20, 5) if hand == "left" else (5, 20)
    mu = np.sin(2 * np.pi * 10 * T + rng.uniform(0, 2 * np.pi))
    noise = rng.normal(scale=5, size=(2, T.size))
    return np.vstack([c3_mu * mu, c4_mu * mu]) + noise


def fake_dataset(n: int, seed: int):
    rng = np.random.default_rng(seed)
    labels = np.array(["left", "right"] * (n // 2))
    return np.array([fake_trial(h, rng) for h in labels]), labels


def test_decoder_learns_the_left_right_difference():
    x, y = fake_dataset(40, seed=0)
    decoder = Decoder(RATE).fit(x, y)
    tx, ty = fake_dataset(20, seed=1)              # fresh trials it has never seen
    assert decoder.score(tx, ty) >= 0.9
    assert decoder.cv_accuracy >= 0.9


def test_guess_returns_a_label_and_confidence():
    x, y = fake_dataset(40, seed=0)
    decoder = Decoder(RATE).fit(x, y)
    g = decoder.guess(fake_trial("right", np.random.default_rng(5)))
    assert g.label == "right" and 0.5 <= g.confidence <= 1


def test_cut_trials_keeps_only_left_and_right_cues():
    data = np.zeros((2, 20 * RATE))
    events = [(0, "rest"), (4 * RATE, "left"), (8 * RATE, "rest"), (12 * RATE, "right"), (19 * RATE, "left")]
    trials, labels = cut_trials(data, events, RATE)
    assert labels.tolist() == ["left", "right"]    # the last cue is too close to the end to cut
    assert trials.shape == (2, 2, 2 * RATE)


def test_referee_makes_one_guess_per_trial_at_2_5_seconds():
    x, y = fake_dataset(40, seed=0)
    referee = TrialReferee(Decoder(RATE).fit(x, y))
    window = fake_trial("left", np.random.default_rng(7))
    chunk = 16                                     # 0.1 s per update
    verdicts = [referee.update("left", chunk, window) for _ in range(40)]   # 4 seconds of a left cue
    made = [(i, v) for i, v in enumerate(verdicts) if v]
    assert len(made) == 1                          # exactly one official guess...
    assert made[0][0] == 24                        # ...at 25 updates x 0.1 s = 2.5 s
    assert made[0][1]["truth"] == "left" and referee.total == 1
    assert len(referee.recent) == 1
    assert referee.update("rest", chunk, window) is None   # rest is never scored


def test_c3_c4_power_shows_which_side_went_quiet():
    power = band_power_uv2(fake_trial("left", np.random.default_rng(3)), RATE, (8, 30))
    assert power[1] < power[0]                     # imagining the LEFT hand: C4 is quieter


@pytest.mark.skipif(not (DATA_DIR / "MNE-eegbci-data").exists(), reason="PhysioNet data not downloaded")
def test_real_volunteer_7_beats_chance_on_an_unseen_run():
    from app.decoder import train_for_subject
    decoder = train_for_subject(7)
    assert decoder.test_accuracy > 0.75            # chance is 0.5
