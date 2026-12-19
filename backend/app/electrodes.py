"""Where each electrode sits on the head, and what that part of the brain mostly does.

EEG electrodes are named with the international 10-20 system. The letters say the area
(F = frontal, C = central, P = parietal, O = occipital, T = temporal; two letters such as
FC or CP sit between two areas). The number says the side: odd = left, even = right,
z ("zero") = the midline. Smaller numbers are closer to the middle.
"""
from __future__ import annotations

import numpy as np

AREAS = [   # (prefix, plain-English description); longest prefixes first
    ("Fp", "forehead, just above the eyes: picks up blinks and eye movements"),
    ("AF", "front of the head: planning and attention, and close to the eyes"),
    ("FC", "between the planning and movement areas: preparing movements"),
    ("FT", "side of the head, front: hearing and language"),
    ("CP", "just behind the movement area: touch and body sense"),
    ("TP", "side of the head, back: hearing and language"),
    ("PO", "back of the head: vision and where things are in space"),
    ("F", "front of the head: planning, attention and decisions"),
    ("C", "top of the head: the movement area (motor cortex)"),
    ("T", "side of the head: hearing, language and memory"),
    ("P", "upper back of the head: where things are in space"),
    ("O", "back of the head: vision (the alpha rhythm is strongest here with eyes closed)"),
]
SPECIAL = {
    "C3": "left movement area, which controls the RIGHT hand",
    "C4": "right movement area, which controls the LEFT hand",
    "Cz": "top of the head: the movement area for the legs and feet",
}


def side(name: str) -> str:
    tail = name.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    if name.lower().endswith("z"):
        return "midline"
    if not tail.isdigit():
        return "unknown"
    return "left" if int(tail) % 2 else "right"


def describe(name: str) -> str:
    if name in SPECIAL:
        return SPECIAL[name]
    for prefix, text in AREAS:
        if name.startswith(prefix):
            return text
    return "position not in the 10-20 system"


def positions(names: list[str]) -> dict[str, list[float]]:
    """2-D head-map positions, seen from above (nose at the top), inside a unit circle.

    The standard 10-20 positions are 3-D points on a head. We flatten them like a map of
    the Earth seen from the North Pole: the top of the head (Cz) is the centre, and the
    distance from the centre is the angle down from the top, so the ear line sits on the circle.
    """
    import mne

    try:
        montage = mne.channels.make_standard_montage("colin27_1020")    # MNE 1.13+
    except ValueError:
        montage = mne.channels.make_standard_montage("standard_1020")   # older MNE
    pos3d = {k.lower(): v for k, v in montage.get_positions()["ch_pos"].items()}
    out = {}
    for name in names:
        p = pos3d.get(name.lower())
        if p is None:
            continue
        x, y, z = p
        down = np.arccos(np.clip(z / np.linalg.norm(p), -1, 1)) / (np.pi / 2)   # 0 at the top, 1 at the ears
        angle = np.arctan2(y, x)
        out[name] = [round(float(down * np.cos(angle)), 3), round(float(down * np.sin(angle)), 3)]
    return out
