"""Offline decision-time sweep: is guessing 2.5 s after the cue too early or too late?

The live referee always guesses 2.5 s after the cue, using the 2 seconds before that
(0.5-2.5 s). People react at different speeds, so for each volunteer we try other
decision times and see how the unseen-run accuracy changes.

Window for decision time t: from max(0.5, t - 2) to t seconds after the cue, so it is
2 s long once t >= 2.5 and shorter (less data) for earlier decisions. Cues in this
dataset last about 4 s, so t stops at 4.0.

Honesty rule: picking each volunteer's best t by looking at the unseen run would be
cheating (the score would be inflated by luck). So the "picked" column chooses t using
only the training runs (5-fold cross-validation), and only then looks at the unseen run.

A second check: a time that looks best on volunteers 1-10 was chosen by looking at their
unseen runs, so it is tested again on fresh volunteers (11-20 by default) before trusting it.

Run from backend/:  python -m app.sweep              (sweep 1-10, check on 11-20)
                    python -m app.sweep 1 10 21 30
Writes docs/decision-time-sweep.md.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

from .decoder import EPOCH_SECONDS, TEST_RUN, TRAIN_RUNS, train_for_subject

DECISION_TIMES = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
CURRENT = EPOCH_SECONDS[1]                      # 2.5 s, what the live referee uses
OUT = Path(__file__).resolve().parents[2] / "docs" / "decision-time-sweep.md"


def window_for(t: float) -> tuple[float, float]:
    return (max(EPOCH_SECONDS[0], t - 2.0), t)


def pick_by_cv(cv: dict[float, float]) -> float:
    """Best cross-validated t; ties go to the time closest to the current 2.5 s."""
    return max(cv, key=lambda t: (round(cv[t], 6), -abs(t - CURRENT)))


def sweep_subject(subject: int) -> tuple[dict[float, float], dict[float, float]]:
    """Cross-validated and unseen-run accuracy at every decision time."""
    cv, test = {}, {}
    for t in DECISION_TIMES:
        d = train_for_subject(subject, window_for(t))
        cv[t], test[t] = d.cv_accuracy, d.test_accuracy
    return cv, test


def main(first: int = 1, last: int = 10, check_first: int = 11, check_last: int = 20) -> None:
    warnings.filterwarnings("ignore")
    import mne
    mne.set_log_level("ERROR")
    rows = []
    for subject in range(first, last + 1):
        cv, test = sweep_subject(subject)
        picked = pick_by_cv(cv)
        rows.append((subject, test, picked))
        cells = "  ".join(f"{t}s {test[t]:.0%}" for t in DECISION_TIMES)
        print(f"volunteer {subject:>3}: {cells}  | picked {picked}s -> {test[picked]:.0%}", flush=True)

    n = len(rows)
    mean_at = {t: sum(r[1][t] for r in rows) / n for t in DECISION_TIMES}
    mean_picked = sum(r[1][r[2]] for r in rows) / n
    best_fixed = max(DECISION_TIMES, key=lambda t: mean_at[t])

    check = []
    for subject in range(check_first, check_last + 1):
        cv, test = sweep_subject(subject)
        check.append((test, pick_by_cv(cv)))
        print(f"check volunteer {subject:>3}: " + "  ".join(f"{t}s {test[t]:.0%}" for t in DECISION_TIMES), flush=True)
    check_at = {t: sum(c[0][t] for c in check) / len(check) for t in DECISION_TIMES}
    check_picked = sum(c[0][c[1]] for c in check) / len(check)
    check_best = max(DECISION_TIMES, key=lambda t: check_at[t])
    head = " | ".join(f"{t} s" for t in DECISION_TIMES)
    lines = [
        "# Decision-time sweep",
        "",
        f"The live referee guesses {CURRENT} s after each cue. This checks, offline, whether that is",
        "too early or too late for each volunteer. Same decoder and split as",
        f"[decoder-results.md](decoder-results.md): train on runs {' and '.join(map(str, TRAIN_RUNS))}, "
        f"score on unseen run {TEST_RUN}.",
        "",
        "Window for decision time *t*: from max(0.5, *t* − 2) to *t* seconds after the cue "
        "(1.5 s and 2.0 s use a shorter window, because less time has passed).",
        "",
        "**Picked** chooses each volunteer's *t* from the training runs only (5-fold cross-validation),",
        "then scores it on the unseen run, so it is not tuned on the test data.",
        "",
        f"| Volunteer | {head} | Picked *t* | Picked score |",
        "|---:|" + "---:|" * len(DECISION_TIMES) + "---:|---:|",
        *[f"| {s} | " + " | ".join(f"{test[t]:.0%}" for t in DECISION_TIMES) + f" | {p} s | {test[p]:.0%} |"
          for s, test, p in rows],
        "| **Average** | " + " | ".join(f"**{mean_at[t]:.0%}**" for t in DECISION_TIMES)
        + f" | | **{mean_picked:.0%}** |",
        "",
        "## What it shows",
        "",
        f"- Fixed {CURRENT} s (current): **{mean_at[CURRENT]:.0%}** average on the unseen run.",
        f"- Best single fixed time: **{best_fixed} s** at **{mean_at[best_fixed]:.0%}** "
        "(chosen by looking at the unseen run, so treat it as an upper bound).",
        f"- Per-volunteer time picked honestly from the training runs: **{mean_picked:.0%}**.",
        "",
        f"## Check on fresh volunteers ({check_first}–{check_last})",
        "",
        f"A best time found on volunteers {first}–{last} could just be luck, so the same sweep runs on",
        "volunteers the choice never looked at:",
        "",
        f"| | {head} | Picked per volunteer |",
        "|---|" + "---:|" * len(DECISION_TIMES) + "---:|",
        f"| Volunteers {first}–{last} | " + " | ".join(f"{mean_at[t]:.0%}" for t in DECISION_TIMES)
        + f" | {mean_picked:.0%} |",
        f"| Volunteers {check_first}–{check_last} | " + " | ".join(f"{check_at[t]:.0%}" for t in DECISION_TIMES)
        + f" | {check_picked:.0%} |",
        "",
        f"- {best_fixed} s on volunteers {first}–{last}: {mean_at[best_fixed]:.0%}. On the fresh volunteers: "
        f"{check_at[best_fixed]:.0%} (vs {check_at[CURRENT]:.0%} at {CURRENT} s; their own best was {check_best} s).",
        f"- Picking a time per volunteer from their training runs: {mean_picked:.0%} and {check_picked:.0%}, "
        f"vs {mean_at[CURRENT]:.0%} and {check_at[CURRENT]:.0%} for a fixed {CURRENT} s.",
        "",
        "Each unseen run has about 15 left/right trials, so one trial is about 7 points and",
        "differences of one or two trials are noise.",
        "",
        "**Verdict** (written by hand from the numbers above; re-check it if you regenerate): no single",
        "decision time wins on both groups of volunteers, and picking a time per volunteer from their",
        "training runs does slightly *worse* than the fixed time. With only about 30 training trials per",
        "volunteer, cross-validation is too noisy to pick a time reliably. So the live referee stays at",
        f"{CURRENT} s, which also matches the window the decoder was trained on. Per-person timing may matter",
        "more with longer calibration sessions; that's worth revisiting with a real headset.",
        "",
        f"Regenerate with `python -m app.sweep {first} {last} {check_first} {check_last}` from `backend/`.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"current {CURRENT}s: {mean_at[CURRENT]:.0%} | best fixed {best_fixed}s: {mean_at[best_fixed]:.0%} "
          f"| picked per volunteer: {mean_picked:.0%}  ->  {OUT}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:5]))
