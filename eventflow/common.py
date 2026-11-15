"""Shared constants and helpers: paths, seeds, log loss, experiment log."""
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
ARTIFACT_DIR = ROOT / "outputs"  # model files, cached arrays (not committed)
EXPERIMENT_LOG = RESULTS_DIR / "experiments.csv"

SEED = 42
EPS = 1e-7

# Test prefixes have between 90 and 220 observed events.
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


def log_loss(y_true, proba) -> float:
    """Multiclass log loss. y_true: int labels, proba: (n, k) rows summing to 1."""
    proba = np.clip(np.asarray(proba, dtype=np.float64), EPS, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(proba[np.arange(len(y_true)), np.asarray(y_true)])))


def accuracy(y_true, proba) -> float:
    return float(np.mean(np.argmax(proba, axis=1) == np.asarray(y_true)))


def log_experiment(part: str, model: str, experiment: str, split: str,
                   logloss: float, acc: float = float("nan"), notes: str = "") -> None:
    """Append one row to results/experiments.csv (the experiment log used in the report)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    new = not EXPERIMENT_LOG.exists()
    with open(EXPERIMENT_LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "part", "model", "experiment", "split", "logloss", "accuracy", "notes"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), part, model, experiment, split,
                    f"{logloss:.4f}", f"{acc:.4f}", notes])
    print(f"[{part}] {model:<14} {experiment:<32} {split:<5} logloss={logloss:.4f} acc={acc:.4f} {notes}")
