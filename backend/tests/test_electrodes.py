"""Electrode names, sides, descriptions and head-map positions (10-20 system)."""
from app.electrodes import describe, positions, side


def test_odd_is_left_even_is_right_z_is_the_middle():
    assert side("C3") == "left" and side("C4") == "right" and side("Cz") == "midline"
    assert side("FC3") == "left" and side("PO8") == "right" and side("FCz") == "midline"


def test_hand_areas_are_explained_crossed():
    assert "RIGHT hand" in describe("C3") and "LEFT hand" in describe("C4")
    assert "movement" in describe("C5")
    assert "touch" in describe("CP3")                 # two-letter prefix wins over "C"
    assert "vision" in describe("Oz")


def test_head_map_puts_the_nose_up_and_left_on_the_left():
    p = positions(["Fz", "Oz", "C3", "C4", "Cz", "NotAnElectrode"])
    assert "NotAnElectrode" not in p
    assert p["Fz"][1] > p["Cz"][1] > p["Oz"][1]       # front is up
    assert p["C3"][0] < p["Cz"][0] < p["C4"][0]       # left is left
    assert abs(p["Cz"][0]) < 0.05 and abs(p["Cz"][1]) < 0.1   # top of the head is the centre
