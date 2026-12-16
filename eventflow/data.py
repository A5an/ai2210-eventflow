"""Loading the data and the local validation split.

* We split whole histories 80/20, so no system is on both sides.
* The test prefixes have 90 to 220 events. So every validation history is scored at EVERY cut from 90
  to 220: the model sees the first `cut` events and predicts the next one.
* Long cuts exist in fewer histories. The weights make every prefix length count the same.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common import DATA_DIR, SEED

EVENTS = [     # the order of the columns in every table of probabilities
    "COMPONENT_REPLACED", "CONTROL_ALERT", "COOLING_ACTIVATED", "COOLING_FAULT", "EMERGENCY_STOP",
    "LOAD_DECREASE", "LOAD_INCREASE", "MAINTENANCE_CHECK", "PRESSURE_WARNING", "RECOVERY", "ROUTINE_CHECK",
    "SENSOR_RESET", "TEMP_WARNING", "VIBRATION_WARNING",
]
N_CLASSES = len(EVENTS)
CAT_COLS = ["severity", "shift_code", "operator_group", "device_family", "firmware_channel"]
NUM_COLS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "ambient_index", "efficiency_estimate",
    "acoustic_level", "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
]
MIN_CUT, MAX_CUT = 90, 220


@dataclass
class History:
    """One system as arrays with one row per event."""
    id: str
    events: np.ndarray   # event types as numbers 0..13
    times: np.ndarray    # timestamps
    cats: np.ndarray     # context columns as numbers, 0 = never seen in training
    nums: np.ndarray     # 16 sensors, NaN = missing

    def __len__(self):
        return len(self.events)

    def first(self, n):
        return History(self.id, self.events[:n], self.times[:n], self.cats[:n], self.nums[:n])


class Target:
    """The predictions we have to make: event number `cut` of history number `history`."""

    def __init__(self, histories, cuts):
        self.histories = histories
        self.cuts = cuts                                  # a list of cuts for every history
        self.history = np.repeat(np.arange(len(histories)), [len(c) for c in cuts])
        self.cut = np.concatenate(cuts)
        self.weight = np.full(len(self.cut), 1 / len(self.cut))
        self.y = None                                     # the true next events


@dataclass
class Data:
    train: list       # 5,200 histories
    val: Target       # 1,300 histories, scored at every cut from 90 to 220
    full: list        # all 6,500 training histories, only for refitting the final models
    test: Target      # 900 prefixes, scored at their end. final.py adds the labels
    cat_sizes: list   # number of different values in every context column


def read_events(name):
    df = pd.read_csv(DATA_DIR / f"eventflow_{name}.csv")
    return df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)


def read_test_labels(ids):
    """Only final.py calls this."""
    labels = pd.read_csv(DATA_DIR / "eventflow_test_labels.csv").set_index("sequence_id").next_event
    return np.array([EVENTS.index(labels[i]) for i in ids])


def to_histories(df, categories):
    ids = df.sequence_id.to_numpy()
    events = pd.Categorical(df.event_type, EVENTS).codes.astype(int)
    cats = np.column_stack([pd.Categorical(df[c].astype(str), categories[c]).codes.astype(int) + 1 for c in CAT_COLS])
    columns = [ids, events, df.timestamp.to_numpy(), cats, df[NUM_COLS].to_numpy(np.float32)]
    borders = np.flatnonzero(ids[1:] != ids[:-1]) + 1     # where the next history begins
    parts = [np.split(column, borders) for column in columns]
    return [History(i[0], *rest) for i, *rest in zip(*parts)]


def next_events(histories, cuts):
    return np.concatenate([h.events[c] for h, c in zip(histories, cuts)])


def make_validation(histories):
    val = Target(histories, [np.arange(MIN_CUT, min(MAX_CUT, len(h) - 1) + 1) for h in histories])
    val.y = next_events(val.histories, val.cuts)
    weight = 1 / np.bincount(val.cut)[val.cut]            # rare long cuts get more weight
    val.weight = weight / weight.sum()
    return val


def split_ids(ids):
    """Random 80/20 split. Returns (train ids, validation ids)."""
    ids = np.random.default_rng(SEED).permutation(ids)
    n_val = round(0.2 * len(ids))
    return set(ids[n_val:]), set(ids[:n_val])


def load_data():
    df, test_df = read_events("train"), read_events("test")
    train_ids, val_ids = split_ids(df.sequence_id.unique())
    train_df = df[df.sequence_id.isin(train_ids)]
    categories = {c: sorted(train_df[c].astype(str).unique()) for c in CAT_COLS}
    full, test = to_histories(df, categories), to_histories(test_df, categories)
    return Data(train=[h for h in full if h.id in train_ids],
                val=make_validation([h for h in full if h.id in val_ids]),
                full=full,
                test=Target(test, [np.array([len(h)]) for h in test]),
                cat_sizes=[len(categories[c]) + 1 for c in CAT_COLS])
