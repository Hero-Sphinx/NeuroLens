"""Motor-imagery decoder: guess which hand someone is imagining from 2 seconds of EEG.

The idea in one line: imagining a hand quietens the mu (8-13 Hz) and beta (13-30 Hz)
rhythms over the OPPOSITE side of the head (left hand -> C4, right hand -> C3).

The recipe, used in BCI research for over 20 years:

1. Band-pass 8-30 Hz: keep only mu and beta, where the "quietening" happens.
2. CSP (Common Spatial Patterns): learns a few weighted mixes of the 16 electrodes whose
   power differs the MOST between left-hand and right-hand trials. Think of it as finding
   the best "listening spots" on the head, automatically.
3. Log-power of each mix: one number per mix, "how loud is that spot right now".
4. LDA (Linear Discriminant Analysis): draws the best straight line between the
   left-hand and right-hand points. Which side of the line = the guess.

Honest testing: we train on two recordings (runs 8 and 12) and test on a third (run 4)
the decoder has never seen. The live demo replays that unseen run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

BAND_HZ = (8.0, 30.0)          # mu + beta
EPOCH_SECONDS = (0.5, 2.5)     # after each cue: skip the first half-second reaction, keep 2 s
TRAIN_RUNS = (8, 12)
TEST_RUN = 4
CLASSES = ("left", "right")


def bandpass(x: np.ndarray, sampling_rate: int) -> np.ndarray:
    """Keep 8-30 Hz. Forwards and backwards (zero phase), so the waves don't get shifted in time."""
    sos = signal.butter(4, BAND_HZ, btype="bandpass", fs=sampling_rate, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def cut_trials(data_uv: np.ndarray, events: list[tuple[int, str]], sampling_rate: int,
               epoch: tuple[float, float] = EPOCH_SECONDS):
    """Cut a slice (default 0.5-2.5 s) after every left/right cue. Returns (trials, labels)."""
    start, stop = (int(s * sampling_rate) for s in epoch)
    trials, labels = [], []
    for onset, label in events:
        if label in CLASSES and onset + stop <= data_uv.shape[1]:
            trials.append(data_uv[:, onset + start: onset + stop])
            labels.append(label)
    return np.array(trials), np.array(labels)


def make_pipeline():
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("csp", CSP(n_components=4, log=True)),   # 4 best "listening spots"
        ("lda", LinearDiscriminantAnalysis()),
    ])


@dataclass
class Guess:
    label: str          # "left" or "right"
    confidence: float   # 0.5 = coin flip, 1.0 = certain


class Decoder:
    def __init__(self, sampling_rate: int) -> None:
        self.sampling_rate = sampling_rate
        self.model = make_pipeline()
        self.cv_accuracy: float | None = None      # on the training runs, by cross-validation
        self.test_accuracy: float | None = None    # on the unseen run

    def _prepare(self, trials: np.ndarray) -> np.ndarray:
        return bandpass(trials, self.sampling_rate)

    def fit(self, trials: np.ndarray, labels: np.ndarray) -> "Decoder":
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedKFold, cross_val_score

        x = self._prepare(trials)
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.cv_accuracy = float(cross_val_score(clone(self.model), x, labels, cv=folds).mean())
        self.model.fit(x, labels)
        return self

    def score(self, trials: np.ndarray, labels: np.ndarray) -> float:
        self.test_accuracy = float(self.model.score(self._prepare(trials), labels))
        return self.test_accuracy

    def guess(self, window_uv: np.ndarray) -> Guess:
        """Guess from one (channels, samples) window, the same length as a training trial."""
        proba = self.model.predict_proba(self._prepare(window_uv[None]))[0]
        best = int(np.argmax(proba))
        return Guess(label=str(self.model.classes_[best]), confidence=round(float(proba[best]), 3))


def train_for_subject(subject: int = 1, epoch: tuple[float, float] = EPOCH_SECONDS) -> Decoder:
    """Train on runs 8 and 12, test on run 4 (never seen in training)."""
    from .playback import load_physionet

    def trials_from(run: int):
        rec = load_physionet(subject, run)
        return cut_trials(rec._data, rec._events, rec.info.sampling_rate, epoch), rec.info.sampling_rate

    parts = [trials_from(r) for r in TRAIN_RUNS]
    rate = parts[0][1]
    x = np.concatenate([p[0][0] for p in parts])
    y = np.concatenate([p[0][1] for p in parts])
    decoder = Decoder(rate).fit(x, y)
    (tx, ty), _ = trials_from(TEST_RUN)
    decoder.score(tx, ty)
    return decoder


class TrialReferee:
    """Makes ONE official guess per imagery trial and keeps score, like a referee.

    The guess is made 2.5 s after the cue, using the last 2 seconds: the same slice of
    time the decoder was trained on (0.5 s to 2.5 s after the cue).
    """

    def __init__(self, decoder: Decoder) -> None:
        self.decoder = decoder
        self.trial_samples = int((EPOCH_SECONDS[1] - EPOCH_SECONDS[0]) * decoder.sampling_rate)
        self.decide_after = int(EPOCH_SECONDS[1] * decoder.sampling_rate)
        self.marker: str | None = None
        self.samples_since_cue = 0
        self.decided = False
        self.correct = 0
        self.total = 0
        self.recent: list[bool] = []                  # last 24 verdicts, for late-joining viewers

    def update(self, marker: str | None, new_samples: int, window: np.ndarray) -> dict | None:
        """Call after every chunk. Returns the verdict at the moment a trial is decided, else None."""
        if marker != self.marker:                      # a new cue: start timing this trial
            self.marker, self.samples_since_cue, self.decided = marker, 0, False
        self.samples_since_cue += new_samples
        if (self.decided or marker not in CLASSES or self.samples_since_cue < self.decide_after
                or window.shape[1] < self.trial_samples):
            return None
        self.decided = True
        g = self.decoder.guess(window[:, -self.trial_samples:])
        self.total += 1
        self.correct += g.label == marker
        self.recent = (self.recent + [g.label == marker])[-24:]
        return {"truth": marker, "guess": g.label, "confidence": g.confidence, "correct": g.label == marker}
