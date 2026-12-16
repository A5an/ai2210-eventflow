"""Simple models to compare with.

  uniform    : 1/14 for every event
  transition : how often does each event follow the last one?
  logreg     : logistic regression on the last event only (the course template)
  logreg-all : logistic regression on all history features

Run:  python -m eventflow.baselines
"""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import save_probabilities, score
from .data import CAT_COLS, N_CLASSES, load_data, next_events
from .features import feature_table, training_cuts

# Every function below trains on `train` and returns the probabilities for `target`.


def uniform(train, target):
    return np.full((len(target.cut), N_CLASSES), 1 / N_CLASSES)


def transition_table(histories):
    counts = np.ones((N_CLASSES, N_CLASSES))              # start at 1, so no probability is zero
    for h in histories:
        np.add.at(counts, (h.events[:-1], h.events[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def transition(train, target):
    last = next_events(target.histories, [c - 1 for c in target.cuts])
    return transition_table(train)[last]


def last_records(histories, cuts):
    """The full row of the last observed event: event type, context columns, sensors."""
    return np.concatenate([np.column_stack([h.events, h.cats, h.nums])[c - 1] for h, c in zip(histories, cuts)])


def logreg(train, target):
    n_cat = 1 + len(CAT_COLS)
    model = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), slice(0, n_cat)),
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), slice(n_cat, None))),
        LogisticRegression(max_iter=400))
    cuts = [np.arange(1, len(h)) for h in train]
    model.fit(last_records(train, cuts), next_events(train, cuts))
    return model.predict_proba(last_records(target.histories, target.cuts))


def logreg_all(train, target):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=200))
    cuts = training_cuts(train, per_history=20)
    model.fit(feature_table(train, cuts), next_events(train, cuts))
    return model.predict_proba(feature_table(target.histories, target.cuts))


def main():
    d = load_data()
    for name, predict in [("uniform", uniform), ("transition", transition), ("logreg", logreg),
                          ("logreg-all", logreg_all)]:
        val = predict(d.train, d.val)
        score(name, "final", val, d.val)
        save_probabilities(name, val, predict(d.full, d.test))


if __name__ == "__main__":
    main()
