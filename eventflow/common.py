"""Shared helpers: paths, log loss, error bars and the experiment log."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"      # small files, committed
OUTPUT_DIR = ROOT / "outputs"       # saved probabilities, not committed
LOSS_DIR = OUTPUT_DIR / "val_loss"  # loss of every single validation prediction
LOSS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def loss_per_row(y, proba):
    """-log(probability of the true event), one value per prediction. The log loss is its mean."""
    proba = np.clip(np.asarray(proba, dtype=float), 1e-7, 1)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return -np.log(proba[np.arange(len(y)), y])


def mean_with_error(values, history, weights):
    """Weighted mean, its standard error and a 95% interval, from a bootstrap.

    Predictions from the same history are not independent, so we resample whole histories.
    """
    total = np.bincount(history, weights * values)
    weight = np.bincount(history, weights)
    n = len(total)
    times_drawn = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=1000)
    means = times_drawn @ total / (times_drawn @ weight)
    low, high = np.quantile(means, [0.025, 0.975])
    return np.average(values, weights=weights), means.std(), low, high


def append_rows(file, rows):
    """Add rows to a CSV file in results/."""
    path = RESULTS_DIR / file
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.4f")


def score(model, experiment, proba, target, split="val", notes=""):
    """Log loss of one model. Adds a row to the experiment log, results/experiments.csv."""
    losses = loss_per_row(target.y, proba)
    loss, se, _, _ = mean_with_error(losses, target.history, target.weight)
    accuracy = np.average(proba.argmax(axis=1) == target.y, weights=target.weight)
    append_rows("experiments.csv", [dict(time=time.strftime("%Y-%m-%d %H:%M"), model=model, experiment=experiment,
                                         split=split, logloss=loss, se=se, accuracy=accuracy, notes=notes)])
    if split == "val":
        np.save(loss_file(model, experiment), losses)
    print(f"{model:<12} {experiment:<55} {split}  log loss {loss:.4f} +- {se:.4f}  accuracy {accuracy:.4f}", flush=True)
    return loss


def loss_file(model, experiment):
    return LOSS_DIR / f"{model}, {experiment}.npy".replace("/", "-")


def save_probabilities(model, val, test):
    """Keep the predictions of a final model for final.py."""
    np.savez(OUTPUT_DIR / f"probs_{model}.npz", val=val, test=test)
