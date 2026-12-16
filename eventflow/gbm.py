"""Gradient boosting on the history features.

Run:  python -m eventflow.gbm tune      # compare settings
      python -m eventflow.gbm ablate    # what does each feature group bring?
      python -m eventflow.gbm final     # best setting on all training rows, predictions for the test set

Tuning and ablations use 40 training rows per history to save time, the final model uses all.
"""
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .common import SEED, save_probabilities, score
from .data import load_data, next_events
from .features import GROUPS, feature_table, training_cuts

GRID = [dict(lr=0.1, leaves=31, l2=10), dict(lr=0.1, leaves=31, l2=1), dict(lr=0.1, leaves=31, l2=50),
        dict(lr=0.1, leaves=15, l2=10), dict(lr=0.1, leaves=63, l2=10), dict(lr=0.05, leaves=31, l2=10)]
BEST = dict(lr=0.05, leaves=31, l2=10)      # the best row of the grid


def make_model(setting, rounds, **options):
    return HistGradientBoostingClassifier(
        learning_rate=setting["lr"], max_leaf_nodes=setting["leaves"], l2_regularization=setting["l2"],
        min_samples_leaf=40, max_iter=rounds, random_state=SEED, **options)


def fit_and_score(d, experiment, setting=BEST, groups=GROUPS, per_history=40):
    """Add trees until the validation loss stops improving. Returns (probabilities, number of rounds)."""
    cuts = training_cuts(d.train, per_history)
    X, y = feature_table(d.train, cuts, groups), next_events(d.train, cuts)
    X_val = feature_table(d.val.histories, d.val.cuts, groups)
    model = make_model(setting, 1000, early_stopping=True, scoring="loss", n_iter_no_change=15, tol=0)
    model.fit(X, y, X_val=X_val, y_val=d.val.y, sample_weight_val=d.val.weight)
    best = int(np.argmax(model.validation_score_))       # number of rounds with the lowest loss
    for rounds, proba in enumerate(model.staged_predict_proba(X_val), start=1):
        if rounds == best:
            break
    score("gbm", experiment, proba, d.val, notes=f"rounds={best} rows={len(y)}")
    return proba, best


def tune(d):
    for s in GRID:
        fit_and_score(d, f"tune lr={s['lr']} leaves={s['leaves']} l2={s['l2']}", s)


def ablate(d):
    for group in GROUPS:
        fit_and_score(d, f"ablation: without {group}", groups=[g for g in GROUPS if g != group])
    fit_and_score(d, "ablation: only lags", groups=["lags"])
    fit_and_score(d, "ablation: only lags, counts, recency, decay", groups=["lags", "counts", "recency", "decay"])
    fit_and_score(d, "ablation: with relative", groups=GROUPS + ["relative"])
    for n in (5, 20):
        fit_and_score(d, f"ablation: {n} training prefixes per history", per_history=n)


def final(d):
    val, rounds = fit_and_score(d, "final", per_history=None)
    cuts = training_cuts(d.full)                          # same setting, now on all 6,500 histories
    model = make_model(BEST, rounds, early_stopping=False)
    model.fit(feature_table(d.full, cuts), next_events(d.full, cuts))
    save_probabilities("gbm", val, model.predict_proba(feature_table(d.test.histories, d.test.cuts)))


if __name__ == "__main__":
    {"tune": tune, "ablate": ablate, "final": final}[sys.argv[1]](load_data())
