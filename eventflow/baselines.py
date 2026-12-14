"""Part A - reference baselines (sanity checks for the pipeline).

  uniform     : 1/14 for every class                                       (brief: ~2.64 on test)
  transition  : P(next | previous event), counts with +1 smoothing         (brief: ~1.81 on test)
  logreg      : logistic regression on the CURRENT event record only       (brief: ~1.75 on test)
  logreg-all  : logistic regression on all engineered history features

The test probabilities are only saved here. They are scored once, in final.py.

Run:  python -m eventflow.baselines
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import ARTIFACT_DIR, set_seed
from .data import N_CLASSES, load_data
from .evaluate import score_on_validation
from .features import N_FEATURES, last_row_table, training_table, validation_table


def transition_table(seqs, alpha: float = 1.0) -> np.ndarray:
    M = np.full((N_CLASSES, N_CLASSES), alpha)
    for s in seqs:
        np.add.at(M, (s.events[:-1], s.events[1:]), 1)
    return M / M.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ current record only

def current_records(seqs, positions):
    """(categorical, numeric) parts of single event rows: the event itself, its context, its sensors."""
    cat = np.concatenate([np.column_stack([s.events[p], s.cats[p]]) for s, p in zip(seqs, positions)])
    num = np.concatenate([s.nums[p] for s, p in zip(seqs, positions)])
    return cat, num


class CurrentRecordModel:
    """Same idea as the course template: one-hot categories + scaled sensors -> logistic regression."""

    def fit(self, cat, num, y):
        self.onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat)
        self.scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(num)
        self.model = LogisticRegression(max_iter=400).fit(self._x(cat, num), y)
        return self

    def _x(self, cat, num):
        return np.concatenate([self.onehot.transform(cat), self.scale.transform(num)], axis=1).astype(np.float32)

    def predict(self, cat, num):
        return self.model.predict_proba(self._x(cat, num))


def all_pairs(seqs):
    """Every (event, next event) pair: positions 0..T-2 and their targets."""
    cat, num = current_records(seqs, [np.arange(len(s) - 1) for s in seqs])
    return cat, num, np.concatenate([s.events[1:] for s in seqs])


def main():
    set_seed()
    d = load_data()
    val = d.val
    last_val = [val.cut[val.idx == i] - 1 for i in range(len(val.seqs))]   # last observed event of each cut
    test = {}

    score_on_validation("A", "uniform", "1/14", np.full((len(val.y), N_CLASSES), 1 / N_CLASSES), val)
    test["uniform"] = np.full((len(d.te), N_CLASSES), 1 / N_CLASSES)

    prev = np.concatenate([s.events[p] for s, p in zip(val.seqs, last_val)])
    score_on_validation("A", "transition", "previous event, +1 smoothing", transition_table(d.tr)[prev], val)
    test["transition"] = transition_table(d.full)[[s.events[-1] for s in d.te]]

    m = CurrentRecordModel().fit(*all_pairs(d.tr))
    score_on_validation("A", "logreg", "current record only", m.predict(*current_records(val.seqs, last_val)), val)
    m = CurrentRecordModel().fit(*all_pairs(d.full))
    test["logreg"] = m.predict(*current_records(d.te, [np.array([len(s) - 1]) for s in d.te]))

    # The same linear model on all history features: shows what the features add on their own.
    def history_logreg(seqs):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=200))
        return m.fit(*training_table(seqs, per_seq=20))

    score_on_validation("A", "logreg-all", f"all {N_FEATURES} history features, C=0.1",
                        history_logreg(d.tr).predict_proba(validation_table(val)), val, "20 prefixes per history")
    test["logreg-all"] = history_logreg(d.full).predict_proba(last_row_table(d.te))

    ARTIFACT_DIR.mkdir(exist_ok=True)
    np.savez(ARTIFACT_DIR / "test_probs_baselines.npz", **test)


if __name__ == "__main__":
    main()
