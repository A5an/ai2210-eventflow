"""Statistics that compare generated sequences with real ones.

`x` is always a table of event numbers with one sequence per row.
"""
import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from .common import SEED
from .data import N_CLASSES


def js_divergence(a, b):
    """How different are the frequencies of the values in a and b? 0 = the same, 1 = nothing in common."""
    _, codes = np.unique(np.concatenate([a.ravel(), b.ravel()]), return_inverse=True)
    p = np.bincount(codes[:a.size], minlength=codes.max() + 1)
    q = np.bincount(codes[a.size:], minlength=codes.max() + 1)
    return jensenshannon(p, q, base=2) ** 2


def ngrams(x, n):
    """Every run of n events as one number, for example (3, 5) -> 3 * 14 + 5."""
    width = x.shape[1] - n + 1
    return sum(x[:, j:j + width] * N_CLASSES ** (n - 1 - j) for j in range(n))


def burst_lengths(x):
    """How long does the same event repeat?"""
    bursts = []
    for row in x:
        starts = np.flatnonzero(np.diff(row)) + 1
        bursts.append(np.diff(np.r_[0, starts, len(row)]))
    return np.concatenate(bursts)


def same_event_again(x, lags):
    """Chance that the event `lag` steps later has the same type."""
    return np.array([(x[:, lag:] == x[:, :-lag]).mean() for lag in lags])


def chance_after(sequences, event, steps, first=None):
    """P(next event is `event`, if it last happened j events ago), for j = 0 .. steps - 1.

    Only the events from number first[i] on are counted as "next event" of sequence i.
    """
    happened, n = np.zeros(steps), np.zeros(steps)
    for i, events in enumerate(sequences):
        t = np.arange(len(events))
        ago = t - np.maximum.accumulate(np.where(events == event, t, -10_000))
        start = 1 if first is None else first[i]
        ago, following = ago[start - 1:-1], events[start:]
        ok = ago < steps
        n += np.bincount(ago[ok], minlength=steps)
        happened += np.bincount(ago[ok], following[ok] == event, minlength=steps)
    return happened / np.maximum(n, 1)


def count_events(x):
    return (x[:, :, None] == np.arange(N_CLASSES)).sum(axis=1)


def classifier_auc(x, real):
    """Can a random forest tell generated from real sequences? 0.5 = it can only guess, 1 = always.

    Row i of both tables continues the same history, so both rows stay in the same fold.
    """
    def describe(x):
        counts, half = count_events(x), x.shape[1] // 2
        change = np.abs(count_events(x[:, :half]) - count_events(x[:, half:])).sum(axis=1)
        repeats = [(x[:, lag:] == x[:, :-lag]).mean(axis=1) for lag in (1, 2, 3, 5, 8, 12, 16)]
        longest = [burst_lengths(row[None]).max() for row in x]
        return np.column_stack([counts, counts.max(axis=1), (counts > 0).sum(axis=1), change, *repeats, longest])

    features = np.concatenate([describe(x), describe(real)])
    generated = np.repeat([1, 0], len(x))
    history = np.tile(np.arange(len(x)), 2)
    forest = RandomForestClassifier(400, min_samples_leaf=10, random_state=SEED, n_jobs=-1)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(forest, features, generated, groups=history, cv=folds, method="predict_proba")
    return roc_auc_score(generated, proba[:, 1])


def longest_copied_piece(x, histories):
    """Length of the longest piece of every sequence that appears word for word in a training history."""
    def text(events):
        return "".join(chr(65 + e) for e in events)

    training = " ".join(text(h.events) for h in histories)
    longest = []
    for row in x:
        row, best = text(row), 0
        for start in range(len(row)):
            while start + best < len(row) and row[start:start + best + 1] in training:
                best += 1
        longest.append(best)
    return np.array(longest)
