"""Part A - reference baselines (sanity checks for the pipeline).

  uniform     : 1/14 for every class                          (reference ~2.64)
  transition  : P(next | previous event), Laplace smoothed     (reference ~1.81)
  logreg      : logistic regression on the CURRENT event record only
                (last event one-hot + its measurements + context) (reference ~1.75)

Run:  python -m eventflow.baselines
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from .common import accuracy, log_experiment, log_loss, set_seed
from .data import N_CLASSES, load_all
from .features import GROUP_SLICES, cached_features


def transition_table(train_seqs, alpha: float = 1.0):
    M = np.full((N_CLASSES, N_CLASSES), alpha)
    for s in train_seqs:
        np.add.at(M, (s.events[:-1], s.events[1:]), 1)
    return M / M.sum(1, keepdims=True)


def current_record_columns():
    """Columns that describe only the last event: lag1 one-hot, its raw sensors, its context."""
    lag1 = np.arange(GROUP_SLICES["lags"].start, GROUP_SLICES["lags"].start + N_CLASSES)
    sens = np.arange(GROUP_SLICES["sensors"].start, GROUP_SLICES["sensors"].stop - 2)[::4]  # *_last
    ctx = np.arange(GROUP_SLICES["context"].start, GROUP_SLICES["context"].start + 5)
    return np.r_[lag1, sens, ctx]


def logreg_model(C=1.0, max_iter=300):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=max_iter))


def main():
    set_seed()
    d = load_all()
    f = cached_features(d)
    yva, yte = d["va_y"], d["te_y"]

    p = np.full((len(yva), N_CLASSES), 1 / N_CLASSES)
    log_experiment("A", "uniform", "1/14", "val", log_loss(yva, p), accuracy(yva, p))

    T = transition_table(d["tr"])
    p = T[[s.events[-1] for s in d["va"]]]
    log_experiment("A", "transition", "prev event, alpha=1", "val", log_loss(yva, p), accuracy(yva, p))

    cols = current_record_columns()
    m = logreg_model().fit(f["Xtr"][:, cols], f["ytr"])
    p = m.predict_proba(f["Xva"][:, cols])
    log_experiment("A", "logreg", "current record only", "val", log_loss(yva, p), accuracy(yva, p))

    # Logistic regression on ALL engineered features: shows the value of the features
    # independent of the model family.
    m = logreg_model(C=0.1, max_iter=200).fit(f["Xtr"], f["ytr"])
    p = m.predict_proba(f["Xva"])
    log_experiment("A", "logreg", "all 222 features, C=0.1", "val", log_loss(yva, p), accuracy(yva, p))

    # Test numbers for the three reference baselines (sanity check against the brief).
    p = np.full((len(yte), N_CLASSES), 1 / N_CLASSES)
    log_experiment("A", "uniform", "1/14", "test", log_loss(yte, p), accuracy(yte, p))
    p = T[[s.events[-1] for s in d["te"]]]
    log_experiment("A", "transition", "prev event, alpha=1", "test", log_loss(yte, p), accuracy(yte, p))
    m = logreg_model().fit(f["Xtr"][:, cols], f["ytr"])
    p = m.predict_proba(f["Xte"][:, cols])
    log_experiment("A", "logreg", "current record only", "test", log_loss(yte, p), accuracy(yte, p))


if __name__ == "__main__":
    main()
