"""Score the decoder on several volunteers and write docs/decoder-results.md
(for people) and docs/decoder-results.json (for the viewer's "average across volunteers").

Run from backend/:  python -m app.evaluate            (volunteers 1-10)
                    python -m app.evaluate 1 20       (volunteers 1-20)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

from .decoder import TEST_RUN, TRAIN_RUNS, train_for_subject

OUT = Path(__file__).resolve().parents[2] / "docs" / "decoder-results.md"
OUT_JSON = OUT.with_suffix(".json")


def main(first: int = 1, last: int = 10) -> None:
    warnings.filterwarnings("ignore")
    rows = []
    for subject in range(first, last + 1):
        d = train_for_subject(subject)
        rows.append((subject, d.cv_accuracy, d.test_accuracy))
        print(f"volunteer {subject:>3}: practice {d.cv_accuracy:.0%}, unseen run {d.test_accuracy:.0%}", flush=True)
    mean = sum(r[2] for r in rows) / len(rows)
    lines = [
        "# Decoder results",
        "",
        f"CSP + LDA on 16 motor-area electrodes, 8-30 Hz. For each volunteer: trained on runs "
        f"{' and '.join(map(str, TRAIN_RUNS))}, then tested on run {TEST_RUN}, which it never saw.",
        "Chance (guessing at random) is 50%. Each run has about 15 left/right trials, so one trial is about 7 points.",
        "",
        "| Volunteer | Practice (5-fold cross-validation) | Unseen run |",
        "|---:|---:|---:|",
        *[f"| {s} | {cv:.0%} | {test:.0%} |" for s, cv, test in rows],
        f"| **Average** | | **{mean:.0%}** |",
        "",
        "Some people's EEG shows the left/right difference clearly and some barely at all, which is",
        "well known in BCI research. The live demo uses volunteer 7, a clear case.",
        "",
        f"Regenerate with `python -m app.evaluate {first} {last}` from `backend/`.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(json.dumps({
        "method": "CSP + LDA, 8-30 Hz",
        "train_runs": list(TRAIN_RUNS),
        "test_run": TEST_RUN,
        "volunteers": [first, last],
        "mean_test_accuracy": round(mean, 3),
        "per_volunteer": [{"volunteer": s, "cv_accuracy": round(cv, 3), "test_accuracy": round(test, 3)}
                          for s, cv, test in rows],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"average on unseen runs: {mean:.0%}  ->  {OUT}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
