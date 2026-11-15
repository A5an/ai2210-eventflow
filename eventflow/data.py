"""Loading, encoding and the local validation split.

Validation design (mirrors the test set):
  * Split *sequences* (not rows) 80/20 into train-part and validation-part, so no
    system appears on both sides.
  * For every validation sequence pick ONE random cut point c with
    MIN_PREFIX <= c <= min(MAX_PREFIX, len-1). The model sees events [0, c) and must
    predict event c. This is exactly how the test prefixes look (90-220 events).
  * Anything learned from data (vocabularies, scalers) is fitted on the train-part only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common import CAT_COLS, DATA_DIR, MAX_PREFIX, MIN_PREFIX, NUM_COLS, SEED

# Fixed, alphabetical class order = column order of every probability matrix.
EVENTS = [
    "COMPONENT_REPLACED", "CONTROL_ALERT", "COOLING_ACTIVATED", "COOLING_FAULT",
    "EMERGENCY_STOP", "LOAD_DECREASE", "LOAD_INCREASE", "MAINTENANCE_CHECK",
    "PRESSURE_WARNING", "RECOVERY", "ROUTINE_CHECK", "SENSOR_RESET",
    "TEMP_WARNING", "VIBRATION_WARNING",
]
EVENT2ID = {e: i for i, e in enumerate(EVENTS)}
N_CLASSES = len(EVENTS)


def load_raw():
    train = pd.read_csv(DATA_DIR / "eventflow_train.csv")
    test = pd.read_csv(DATA_DIR / "eventflow_test.csv")
    labels = pd.read_csv(DATA_DIR / "eventflow_test_labels.csv")
    for df in (train, test):
        df.sort_values(["sequence_id", "event_index"], inplace=True)
        df.reset_index(drop=True, inplace=True)
    return train, test, labels


@dataclass
class Seq:
    """One system history as numpy arrays (all of the same length T)."""
    sid: str
    events: np.ndarray   # (T,) int event ids
    times: np.ndarray    # (T,) float timestamps
    cats: np.ndarray     # (T, len(CAT_COLS)) int codes (0 = unknown)
    nums: np.ndarray     # (T, len(NUM_COLS)) float, NaN where missing


class Encoder:
    """Category vocabularies, fitted on the train-part only."""

    def fit(self, df: pd.DataFrame):
        self.vocab = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].astype(str).unique()))}
                      for c in CAT_COLS}
        self.cat_sizes = [len(self.vocab[c]) + 1 for c in CAT_COLS]
        return self

    def to_seqs(self, df: pd.DataFrame) -> list:
        ev = df["event_type"].map(EVENT2ID).fillna(-1).astype(int).to_numpy()
        cats = np.stack([df[c].astype(str).map(self.vocab[c]).fillna(0).astype(int).to_numpy()
                         for c in CAT_COLS], axis=1)
        nums = df[NUM_COLS].to_numpy(dtype=np.float32)
        times = df["timestamp"].to_numpy(dtype=np.float64)
        bounds = np.flatnonzero(df["sequence_id"].to_numpy()[1:] != df["sequence_id"].to_numpy()[:-1]) + 1
        starts = np.r_[0, bounds]
        ends = np.r_[bounds, len(df)]
        sids = df["sequence_id"].to_numpy()
        return [Seq(sids[s], ev[s:e], times[s:e], cats[s:e], nums[s:e]) for s, e in zip(starts, ends)]


def split_sequences(seqs: list, val_frac: float = 0.2, seed: int = SEED):
    """Group split by sequence. Returns (train_seqs, val_seqs, val_cuts)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(seqs))
    n_val = int(round(val_frac * len(seqs)))
    val = [seqs[i] for i in sorted(idx[:n_val])]
    tr = [seqs[i] for i in sorted(idx[n_val:])]
    cuts = np.array([rng.integers(MIN_PREFIX, min(MAX_PREFIX, len(s.events) - 1) + 1) for s in val])
    return tr, val, cuts


def truncate(seqs: list, cuts) -> list:
    """Keep only the observed prefix [0, cut) of each sequence."""
    return [Seq(s.sid, s.events[:c], s.times[:c], s.cats[:c], s.nums[:c]) for s, c in zip(seqs, cuts)]


def load_all(val_frac: float = 0.2, seed: int = SEED):
    """Convenience: everything most scripts need.

    Returns dict with
      tr        list[Seq]  full histories of the train-part
      va        list[Seq]  validation prefixes (already cut), va_y = true next event
      te        list[Seq]  test prefixes, te_y = true next event (final evaluation only)
      enc       fitted Encoder
    """
    train_df, test_df, labels = load_raw()
    seqs = Encoder().fit(train_df).to_seqs(train_df)  # temporary encoding for splitting only
    tr, va_full, cuts = split_sequences(seqs, val_frac, seed)
    tr_ids = {s.sid for s in tr}
    enc = Encoder().fit(train_df[train_df["sequence_id"].isin(tr_ids)])
    seqs = enc.to_seqs(train_df)
    by_id = {s.sid: s for s in seqs}
    tr = [by_id[s.sid] for s in tr]
    va_full = [by_id[s.sid] for s in va_full]
    va = truncate(va_full, cuts)
    va_y = np.array([s.events[c] for s, c in zip(va_full, cuts)])
    te = enc.to_seqs(test_df)
    lab = labels.set_index("sequence_id")["next_event"]
    te_y = np.array([EVENT2ID[lab[s.sid]] for s in te])
    return dict(tr=tr, va=va, va_y=va_y, va_full=va_full, va_cuts=cuts, te=te, te_y=te_y, enc=enc)
