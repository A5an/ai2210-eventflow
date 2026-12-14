"""Loading, encoding and the local validation split.

Validation design (mirrors the test set)
----------------------------------------
* We split *histories* (not rows) 80/20 into a train-part and a validation-part, so no system
  appears on both sides.
* The test prefixes are spread evenly over 90..220 observed events. So we score every validation
  history at EVERY cut c with 90 <= c <= 220: the model sees events [0, c) and must predict event c.
  Long cuts exist in fewer histories, so each cut gets a weight that makes every prefix length
  count the same, as in the test set.
* Using all cuts (about 120,000 predictions) instead of one cut per history (1,300) makes the
  validation score much less noisy. Errors are computed by resampling whole histories.
* Anything learned from data (vocabularies, scalers) is fitted on the train-part only.

The test labels are read by `load_test_labels`, which only `eventflow/final.py` calls.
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


# ------------------------------------------------------------------ raw files

def read_events(name: str) -> pd.DataFrame:
    """name: "train" or "test". Rows sorted by history and time."""
    df = pd.read_csv(DATA_DIR / f"eventflow_{name}.csv")
    return df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)


def load_test_labels(sequence_ids) -> np.ndarray:
    """True next events of the test histories. Only for the final evaluation (final.py)."""
    lab = pd.read_csv(DATA_DIR / "eventflow_test_labels.csv").set_index("sequence_id")["next_event"]
    return np.array([EVENT2ID[lab[s]] for s in sequence_ids])


# ------------------------------------------------------------------ histories as arrays

@dataclass
class Seq:
    """One system history as numpy arrays (all of the same length T)."""
    sid: str
    events: np.ndarray   # (T,) int event ids
    times: np.ndarray    # (T,) float timestamps
    cats: np.ndarray     # (T, len(CAT_COLS)) int codes (0 = unknown)
    nums: np.ndarray     # (T, len(NUM_COLS)) float, NaN where missing

    def __len__(self):
        return len(self.events)

    def prefix(self, cut: int) -> "Seq":
        """Only the first `cut` events."""
        return Seq(self.sid, self.events[:cut], self.times[:cut], self.cats[:cut], self.nums[:cut])


class Encoder:
    """Category vocabularies. Fitted on the train-part only; unseen values become 0."""

    def fit(self, df: pd.DataFrame):
        self.vocab = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].astype(str).unique()))}
                      for c in CAT_COLS}
        self.cat_sizes = [len(self.vocab[c]) + 1 for c in CAT_COLS]
        return self

    def to_seqs(self, df: pd.DataFrame) -> list:
        ev = df["event_type"].map(EVENT2ID).to_numpy()
        cats = np.stack([df[c].astype(str).map(self.vocab[c]).fillna(0).astype(int).to_numpy()
                         for c in CAT_COLS], axis=1)
        nums = df[NUM_COLS].to_numpy(dtype=np.float32)
        times = df["timestamp"].to_numpy(dtype=np.float64)
        sids = df["sequence_id"].to_numpy()
        starts = np.r_[0, np.flatnonzero(sids[1:] != sids[:-1]) + 1]
        ends = np.r_[starts[1:], len(df)]
        return [Seq(sids[s], ev[s:e], times[s:e], cats[s:e], nums[s:e]) for s, e in zip(starts, ends)]


# ------------------------------------------------------------------ validation

@dataclass
class ValSet:
    """Validation histories and every (history, cut) pair we score."""
    seqs: list
    idx: np.ndarray      # (n,) which history
    cut: np.ndarray      # (n,) number of observed events; the target is event number `cut`
    y: np.ndarray        # (n,) true next event
    w: np.ndarray        # (n,) weights, sum to 1; every prefix length 90..220 counts the same


def make_valset(seqs: list) -> ValSet:
    pairs = np.array([(i, c) for i, s in enumerate(seqs)
                      for c in range(MIN_PREFIX, min(MAX_PREFIX, len(s) - 1) + 1)])
    idx, cut = pairs[:, 0], pairs[:, 1]
    n_with_cut = np.bincount(cut)
    w = 1.0 / n_with_cut[cut]
    y = np.array([seqs[i].events[c] for i, c in pairs])
    return ValSet(seqs, idx, cut, y, w / w.sum())


def split_ids(ids: np.ndarray, val_frac: float = 0.2, seed: int = SEED):
    """Random 80/20 split of history ids. Returns (train ids, validation ids)."""
    idx = np.random.default_rng(seed).permutation(len(ids))
    n_val = int(round(val_frac * len(ids)))
    return set(ids[idx[n_val:]]), set(ids[idx[:n_val]])


@dataclass
class Data:
    tr: list        # train-part histories (5,200)
    val: ValSet     # validation-part histories (1,300) and all scored cuts
    full: list      # all 6,500 training histories, used only to refit the final models
    te: list        # test prefixes (900), no labels
    cat_sizes: list


def load_data() -> Data:
    """Everything the model scripts need. Does not read the test labels."""
    df, test_df = read_events("train"), read_events("test")
    tr_ids, va_ids = split_ids(df["sequence_id"].unique())
    enc = Encoder().fit(df[df["sequence_id"].isin(tr_ids)])
    full = enc.to_seqs(df)
    return Data(tr=[s for s in full if s.sid in tr_ids],
                val=make_valset([s for s in full if s.sid in va_ids]),
                full=full, te=enc.to_seqs(test_df), cat_sizes=enc.cat_sizes)
