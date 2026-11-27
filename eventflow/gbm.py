"""Part A - classical model: gradient-boosted trees on the engineered prefix features.

Steps:
  1. tune   : small grid over learning rate / tree size / L2; number of trees chosen
              by watching validation log loss after every boosting round
  2. ablate : drop one feature group at a time (and "lags only") with the best settings
  3. extra  : effect of the number of sampled training prefixes per sequence
  4. save   : validation + test probabilities of the best model -> outputs/

Run:  python -m eventflow.gbm [tune|ablate|final|all]
"""
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .common import ARTIFACT_DIR, RESULTS_DIR, SEED, accuracy, log_experiment, log_loss, set_seed
from .data import load_all
from .features import GROUPS, cached_features, select_groups

BEST_PATH = RESULTS_DIR / "gbm_best_params.json"


def fit_gbm(X, y, Xva, yva, lr=0.05, leaves=31, l2=1.0, max_iter=800, min_leaf=40):
    """Fit with a generous number of rounds, then pick the round with the best validation loss."""
    m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2,
                                       min_samples_leaf=min_leaf, max_iter=max_iter,
                                       early_stopping=False, random_state=SEED)
    m.fit(X, y)
    losses = [log_loss(yva, p) for p in m.staged_predict_proba(Xva)]
    best = int(np.argmin(losses))
    return m, best + 1, losses[best]


def predict_at(m, X, n_iter):
    for i, p in enumerate(m.staged_predict_proba(X)):
        if i + 1 == n_iter:
            return p
    return p


def tune(f):
    # learning rate 0.1: tree size x L2; then the best shape again with a smaller learning rate
    grid = [(0.1, 15, 1.0), (0.1, 31, 1.0), (0.1, 63, 1.0), (0.1, 31, 0.0), (0.1, 31, 10.0), (0.05, 31, 1.0)]
    best = None
    for lr, leaves, l2 in grid:
        max_iter = 300 if lr == 0.1 else 600
        m, n, loss = fit_gbm(f["Xtr"], f["ytr"], f["Xva"], f["yva"], lr, leaves, l2, max_iter)
        p = predict_at(m, f["Xva"], n)
        log_experiment("A", "gbm", f"tune lr={lr} leaves={leaves} l2={l2}", "val", loss,
                       accuracy(f["yva"], p), f"best_iter={n}")
        if best is None or loss < best["loss"]:
            best = dict(lr=lr, leaves=leaves, l2=l2, n_iter=n, loss=loss)
    BEST_PATH.write_text(json.dumps(best, indent=2))
    return best


def ablate(f, best):
    kw = dict(lr=best["lr"], leaves=best["leaves"], l2=best["l2"], max_iter=best["n_iter"] + 200)
    for drop in GROUPS:
        keep = [g for g in GROUPS if g != drop]
        m, n, loss = fit_gbm(select_groups(f["Xtr"], keep), f["ytr"], select_groups(f["Xva"], keep), f["yva"], **kw)
        log_experiment("A", "gbm", f"ablation: without {drop}", "val", loss, notes=f"best_iter={n}")
    for only in (["lags"], ["lags", "counts", "recency"]):
        m, n, loss = fit_gbm(select_groups(f["Xtr"], only), f["ytr"], select_groups(f["Xva"], only), f["yva"], **kw)
        log_experiment("A", "gbm", f"ablation: only {'+'.join(only)}", "val", loss, notes=f"best_iter={n}")


def rows_per_sequence(d, best):
    kw = dict(lr=best["lr"], leaves=best["leaves"], l2=best["l2"], max_iter=best["n_iter"] + 200)
    for per in (5, 40):
        f = cached_features(d, per_seq=per)
        m, n, loss = fit_gbm(f["Xtr"], f["ytr"], f["Xva"], f["yva"], **kw)
        log_experiment("A", "gbm", f"training prefixes per sequence={per}", "val", loss, notes=f"best_iter={n}")


def final(f, best):
    m, n, loss = fit_gbm(f["Xtr"], f["ytr"], f["Xva"], f["yva"], best["lr"], best["leaves"], best["l2"],
                         best["n_iter"])
    pva = predict_at(m, f["Xva"], best["n_iter"])
    pte = predict_at(m, f["Xte"], best["n_iter"])
    ARTIFACT_DIR.mkdir(exist_ok=True)
    np.savez(ARTIFACT_DIR / "probs_gbm.npz", val=pva, test=pte)
    log_experiment("A", "gbm", "final (best params)", "val", log_loss(f["yva"], pva), accuracy(f["yva"], pva))
    # feature importance by group via permutation on validation (group-level, cheap)
    rng = np.random.default_rng(SEED)
    from .features import GROUP_SLICES
    base = log_loss(f["yva"], pva)
    imp = {}
    for g in GROUPS:
        Xp = f["Xva"].copy()
        sl = GROUP_SLICES[g]
        Xp[:, sl] = Xp[rng.permutation(len(Xp)), sl]
        imp[g] = round(log_loss(f["yva"], predict_at(m, Xp, best["n_iter"])) - base, 4)
    (RESULTS_DIR / "gbm_group_permutation_importance.json").write_text(json.dumps(imp, indent=2))
    print("permutation importance (val log loss increase):", imp)


def main():
    set_seed()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    d = load_all()
    f = cached_features(d)
    best = tune(f) if what in ("tune", "all") else json.loads(BEST_PATH.read_text())
    if what in ("ablate", "all"):
        ablate(f, best)
        rows_per_sequence(d, best)
    if what in ("final", "all"):
        final(f, best)


if __name__ == "__main__":
    main()
