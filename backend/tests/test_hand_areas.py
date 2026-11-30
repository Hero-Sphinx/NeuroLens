"""Hand-area meter tests, with fake C3/C4 signals whose power we control."""
import numpy as np

from app.hand_areas import HandAreaMeter

RATE = 160
T = np.arange(2 * RATE) / RATE


def window(c3_amp: float, c4_amp: float) -> np.ndarray:
    """A 10 Hz mu rhythm at C3 and C4 with the given sizes. Power grows with size squared."""
    mu = np.sin(2 * np.pi * 10 * T)
    return np.vstack([c3_amp * mu, c4_amp * mu])


def test_no_change_until_rest_has_been_seen():
    meter = HandAreaMeter(RATE)
    assert meter.change(meter.power(window(10, 10))) is None


def test_change_is_percent_of_the_resting_level():
    meter = HandAreaMeter(RATE)
    meter.observe_rest(meter.power(window(10, 10)))
    change = meter.change(meter.power(window(10 / np.sqrt(2), 10)))   # C3 power halves, C4 stays
    assert abs(change[0] - -50) < 1 and abs(change[1]) < 1


def test_averages_reveal_the_opposite_side_dropping_more():
    meter = HandAreaMeter(RATE)
    meter.observe_rest(meter.power(window(10, 10)))
    rng = np.random.default_rng(0)
    for _ in range(10):
        # Left hand: BOTH sides drop, C4 (opposite side) a little more, plus noise.
        meter.add_trial("left", meter.power(window(7 + rng.normal(0, .5), 6 + rng.normal(0, .5))))
        meter.add_trial("right", meter.power(window(6 + rng.normal(0, .5), 7 + rng.normal(0, .5))))
    avg = meter.averages()
    assert avg["left"]["n"] == avg["right"]["n"] == 10
    assert avg["left"]["C4"] < avg["left"]["C3"] < 0      # both drop, C4 more
    assert avg["right"]["C3"] < avg["right"]["C4"] < 0    # both drop, C3 more


def test_rest_level_follows_slowly():
    meter = HandAreaMeter(RATE)
    meter.observe_rest(np.array([100.0, 100.0]))
    meter.observe_rest(np.array([200.0, 200.0]))
    assert 100 < meter.baseline[0] < 150                  # one new reading nudges, doesn't replace
