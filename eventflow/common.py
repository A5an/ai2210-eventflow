"""Shared constants and helpers: paths, seeds, log loss, bootstrap errors, experiment log."""
import csv
import os
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"
ARTIFACT_DIR = ROOT / "outputs"  # model files, cached arrays (not committed)
EXPERIMENT_LOG = RESULTS_DIR / "experiments.csv"

SEED = 42
EPS = 1e-7

# The observed test prefixes have between 90 and 220 events.
MIN_PREFIX = 90
MAX_PREFIX = 220

CAT_COLS = ["severity", "shift_code", "operator_group", "device_family", "firmware_channel"]
NUM_COLS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading",
    "vibration_probe_b", "pressure_reading", "power_draw", "coolant_flow",
    "control_signal", "ambient_index", "efficiency_estimate", "acoustic_level",
    "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ metrics

def sample_nll(y_true, proba) -> np.ndarray:
    """-log(probability given to the true class), one value per prediction."""
    proba = np.clip(np.asarray(proba, dtype=np.float64), EPS, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return -np.log(proba[np.arange(len(y_true)), np.asarray(y_true)])


def log_loss(y_true, proba, weights=None) -> float:
    """Multiclass log loss (optionally a weighted mean over predictions)."""
    return float(np.average(sample_nll(y_true, proba), weights=weights))


def accuracy(y_true, proba, weights=None) -> float:
    return float(np.average(np.argmax(proba, axis=1) == np.asarray(y_true), weights=weights))


def _bootstrap_means(values, groups, weights, n_boot, seed):
    """Weighted means of `values` over bootstrap samples of whole groups (= histories).

    Predictions from the same history are not independent, so we resample histories, not rows.
    """
    _, g = np.unique(groups, return_inverse=True)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=np.float64)
    num = np.bincount(g, w * values)
    den = np.bincount(g, w)
    n = len(num)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
    return counts @ num / (counts @ den)


def bootstrap_se(values, groups, weights=None, n_boot: int = 1000, seed: int = SEED) -> float:
    """Standard error of a mean loss, from resampling histories."""
    return float(_bootstrap_means(np.asarray(values), groups, weights, n_boot, seed).std())


def paired_difference(values_a, values_b, groups, weights=None, n_boot: int = 1000, seed: int = SEED):
    """Mean of (a - b) on the same predictions, with a 95% bootstrap interval over histories."""
    d = np.asarray(values_a) - np.asarray(values_b)
    lo, hi = np.quantile(_bootstrap_means(d, groups, weights, n_boot, seed), [0.025, 0.975])
    return float(np.average(d, weights=weights)), float(lo), float(hi)


# ------------------------------------------------------------------ experiment log

LOG_COLUMNS = ["time", "part", "model", "experiment", "split", "logloss", "se", "accuracy", "notes"]


def log_experiment(part: str, model: str, experiment: str, split: str, logloss: float,
                   se: float = float("nan"), acc: float = float("nan"), notes: str = "") -> None:
    """Append one row to results/experiments.csv (the experiment log used in the report)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    new = not EXPERIMENT_LOG.exists()
    with open(EXPERIMENT_LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_COLUMNS)
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), part, model, experiment, split,
                    f"{logloss:.4f}", f"{se:.4f}", f"{acc:.4f}", notes])
    print(f"[{part}] {model:<14} {experiment:<40} {split:<5} logloss={logloss:.4f} "
          f"se={se:.4f} acc={acc:.4f} {notes}", flush=True)
