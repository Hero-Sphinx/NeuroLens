"""Decision-time sweep rules: the windows it cuts, and how it picks a time without peeking."""
from app.sweep import pick_by_cv, window_for


def test_window_is_two_seconds_ending_at_the_decision_time():
    assert window_for(2.5) == (0.5, 2.5)       # the live referee's window
    assert window_for(4.0) == (2.0, 4.0)


def test_early_decisions_never_reach_back_before_half_a_second():
    assert window_for(1.5) == (0.5, 1.5)       # skips the first half-second reaction


def test_pick_uses_cross_validation_and_breaks_ties_towards_2_5_s():
    assert pick_by_cv({2.0: 0.6, 2.5: 0.7, 3.0: 0.8}) == 3.0
    assert pick_by_cv({2.0: 0.8, 2.5: 0.8, 3.5: 0.8}) == 2.5
