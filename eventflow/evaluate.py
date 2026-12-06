"""One place that scores a model on the validation set and writes the experiment log.

Every model is scored on the same (history, cut) pairs. The loss of each prediction is saved in
outputs/val_nll/, so any two runs can be compared pair by pair (`compare`).
"""
import numpy as np

from .common import (ARTIFACT_DIR, accuracy, bootstrap_se, log_experiment, log_loss, paired_difference,
                     sample_nll)

NLL_DIR = ARTIFACT_DIR / "val_nll"


def _path(model, experiment):
    safe = "".join(c if c.isalnum() or c in "-." else "_" for c in f"{model}__{experiment}")
    return NLL_DIR / f"{safe}.npy"


def score_on_validation(part, model, experiment, proba, val, notes="") -> float:
    """Log loss on the validation set. Appends a row to results/experiments.csv."""
    nll = sample_nll(val.y, proba)
    loss = log_loss(val.y, proba, val.w)
    NLL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_path(model, experiment), nll.astype(np.float32))
    log_experiment(part, model, experiment, "val", loss, bootstrap_se(nll, val.idx, val.w),
                   accuracy(val.y, proba, val.w), notes)
    return loss


def saved_nll(model, experiment):
    """Loss of every validation prediction of an earlier run."""
    return np.load(_path(model, experiment)).astype(np.float64)


def compare(a, b, val):
    """(loss of a) - (loss of b) with a 95% interval; a and b are (model, experiment) pairs."""
    return paired_difference(saved_nll(*a), saved_nll(*b), val.idx, val.w)
