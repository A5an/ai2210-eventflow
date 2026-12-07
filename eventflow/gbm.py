"""Part A - classical model: gradient-boosted trees on the engineered history features.

Steps:
  tune   : small grid over learning rate, tree size and L2. Boosting stops when the validation log
           loss has not improved for 15 rounds, and the best round is kept.
  ablate : one change at a time from the best setting: drop a feature group, keep only some groups,
           add a group, or use fewer training prefixes per history
  final  : best setting on ALL prefixes (like the networks, which train on every position), then
           refitted on all 6,500 training histories for the test set

Tuning and ablations use 40 prefixes per history to save time.

Run:  python -m eventflow.gbm [tune|ablate|final|all]
"""
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .common import ARTIFACT_DIR, RESULTS_DIR, SEED, set_seed
from .data import load_data
from .evaluate import score_on_validation
from .features import EXTRA_GROUPS, GROUPS, last_row_table, select_groups, training_table, validation_table

BEST_PATH = RESULTS_DIR / "gbm_best_params.json"
PER_SEQ = 40
GRID = [dict(lr=0.1, leaves=31, l2=10.0), dict(lr=0.1, leaves=31, l2=1.0), dict(lr=0.1, leaves=31, l2=50.0),
        dict(lr=0.1, leaves=15, l2=10.0), dict(lr=0.1, leaves=63, l2=10.0), dict(lr=0.05, leaves=31, l2=10.0)]


def make_model(p, n_trees, **kw):
    return HistGradientBoostingClassifier(learning_rate=p["lr"], max_leaf_nodes=p["leaves"],
                                          l2_regularization=p["l2"], min_samples_leaf=40, max_iter=n_trees,
                                          random_state=SEED, **kw)


def fit_and_stop(X, y, Xva, val, p):
    """Boost until the validation loss stops improving. Returns (probabilities, best number of rounds)."""
    m = make_model(p, 1000, early_stopping=True, scoring="loss", n_iter_no_change=15, tol=0)
    m.fit(X, y, X_val=Xva, y_val=val.y, sample_weight_val=val.w)
    best = int(np.argmax(m.validation_score_))          # entry i = score after i rounds
    for i, proba in enumerate(m.staged_predict_proba(Xva), start=1):
        if i == best:
            return proba.copy(), best


def tune(d, Xva):
    X, y = training_table(d.tr, PER_SEQ)
    best = None
    for p in GRID:
        proba, n = fit_and_stop(X, y, Xva, d.val, p)
        name = "tune " + " ".join(f"{k}={v}" for k, v in p.items())
        loss = score_on_validation("A", "gbm", name, proba, d.val, f"rounds={n} rows={len(y)}")
        if best is None or loss < best["val_logloss"]:
            best = dict(p, experiment=name, val_logloss=loss)
    BEST_PATH.write_text(json.dumps(best, indent=2))


def ablate(d, Xva, best):
    X, y = training_table(d.tr, PER_SEQ)
    keep_sets = {f"without {g}": [x for x in GROUPS if x != g] for g in GROUPS}
    keep_sets["only lags"] = ["lags"]
    keep_sets["only lags, counts, recency, decay"] = ["lags", "counts", "recency", "decay"]
    for name, keep in keep_sets.items():
        proba, n = fit_and_stop(select_groups(X, keep), y, select_groups(Xva, keep), d.val, best)
        score_on_validation("A", "gbm", f"ablation: {name}", proba, d.val, f"rounds={n}")
    wider = GROUPS + EXTRA_GROUPS
    proba, n = fit_and_stop(*training_table(d.tr, PER_SEQ, groups=wider), validation_table(d.val, wider), d.val, best)
    score_on_validation("A", "gbm", "ablation: with relative", proba, d.val, f"rounds={n}")
    for per_seq in (5, 20):
        X, y = training_table(d.tr, per_seq)
        proba, n = fit_and_stop(X, y, Xva, d.val, best)
        score_on_validation("A", "gbm", f"ablation: {per_seq} training prefixes per history", proba, d.val,
                            f"rounds={n} rows={len(y)}")


def final(d, Xva, best):
    X, y = training_table(d.tr)
    val_proba, n = fit_and_stop(X, y, Xva, d.val, best)
    score_on_validation("A", "gbm", "final, all training prefixes", val_proba, d.val, f"rounds={n} rows={len(y)}")
    X, y = training_table(d.full)                       # same setting, all 6,500 training histories
    test_proba = make_model(best, n, early_stopping=False).fit(X, y).predict_proba(last_row_table(d.te))
    ARTIFACT_DIR.mkdir(exist_ok=True)
    np.savez(ARTIFACT_DIR / "probs_gbm.npz", val=val_proba, test=test_proba)


def main():
    set_seed()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    d = load_data()
    Xva = validation_table(d.val)
    if what in ("tune", "all"):
        tune(d, Xva)
    best = json.loads(BEST_PATH.read_text())
    if what in ("ablate", "all"):
        ablate(d, Xva, best)
    if what in ("final", "all"):
        final(d, Xva, best)


if __name__ == "__main__":
    main()
