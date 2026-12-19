"""Draw the before/after blink-removal figure: docs/screenshots/week-5-blink-removal.png.

Run from backend/:  python -m app.blink_figure          (volunteer 7)
                    python -m app.blink_figure 3
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .blinks import FRONTAL, calibrate_for_subject
from .decoder import TEST_RUN
from .dsp import StreamFilter
from .playback import MOTOR_CHANNELS, load_channels

OUT = Path(__file__).resolve().parents[2] / "docs" / "screenshots" / "week-5-blink-removal.png"
SHOW = ["Fz", "FCz", "C3", "C4"]
SECONDS = 6


def main(subject: int = 7) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    remover = calibrate_for_subject(subject)
    data, rate = load_channels(subject, TEST_RUN, MOTOR_CHANNELS + list(FRONTAL))
    filtered = StreamFilter(rate, data.shape[0]).apply(data)
    before, forehead = filtered[:len(MOTOR_CHANNELS)], filtered[len(MOTOR_CHANNELS):].mean(axis=0)
    after = remover.apply(before)

    chunk = 6
    flags = [remover.blink_in(before[:, i:i + chunk]) for i in range(0, before.shape[1], chunk)]
    blinks = np.flatnonzero(flags) * chunk
    span = SECONDS * rate
    # Show the stretch with the most blinks (skipping the first 10 s).
    start = max(range(10 * rate, before.shape[1] - span, rate // 2),
                key=lambda s: int(((blinks >= s) & (blinks < s + span)).sum()))
    part = slice(start, start + span)
    t = np.arange(span) / rate

    fig, axes = plt.subplots(len(SHOW) + 1, 1, figsize=(11, 7.2), sharex=True, facecolor="#060a14")

    def style(ax, label):
        ax.set_facecolor("#0c1324")
        ax.set_ylabel(label, color="#eaf0fb", rotation=0, ha="right", va="center")
        ax.tick_params(colors="#8b9bbd")
        for spine in ax.spines.values():
            spine.set_color("#1a2643")

    axes[0].plot(t, forehead[part], color="#ffd36e", lw=1.1)
    style(axes[0], "Forehead\n(Fp1/Fp2)\nµV")
    for b in blinks[(blinks >= start) & (blinks < start + span)]:
        for ax in axes:
            ax.axvspan((b - start) / rate - 0.1, (b - start) / rate + 0.25, color="#ffd36e", alpha=.08, lw=0)
    for ax, ch in zip(axes[1:], SHOW):
        i = MOTOR_CHANNELS.index(ch)
        ax.plot(t, before[i, part], color="#ff6b81", lw=1.1, label="before (with blinks)")
        ax.plot(t, after[i, part], color="#6ee7f9", lw=1.1, label="after ICA blink removal")
        style(ax, f"{ch}\nµV")
    axes[1].legend(loc="upper left", facecolor="#101a31", edgecolor="#1a2643", labelcolor="#eaf0fb",
                   fontsize=9, ncol=2)
    axes[-1].set_xlabel("seconds  ·  shaded = blink spotted", color="#8b9bbd")
    fig.suptitle(f"NeuroLens · blink removal with ICA · PhysioNet volunteer {subject}, unseen run {TEST_RUN}",
                 color="#eaf0fb", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130, facecolor=fig.get_facecolor())
    print(f"saved {OUT}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
