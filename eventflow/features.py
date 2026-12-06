"""Hand-made features of the observed history (used by the classical models).

`history_features(seq)` returns one row per position. Row t is computed ONLY from events 0..t, so
it is exactly what we know when we have to predict event t+1. Nothing from the future is used
(tests/test_no_leakage.py checks this).

Features are grouped so that whole groups can be switched off in ablations:

  lags     : the last 5 events (one-hot)                        -> "what just happened"
  counts   : share of each event type in the last 10 / 50 / all events
  recency  : how many events ago / how much time ago each event type last occurred
  decay    : event counts that fade with time (half-life 3, 10 and 30 events)
  gaps     : time gaps between events (last gaps, recent and long-run averages)
  sensors  : last value, 5-event average, 20-event average minus long-run average, 10-event slope,
             and how many values are missing
  context  : last severity, shift, operator, device family, firmware; mean severity; position; time
  relative : (tried, did not help, off by default) each system's own average level of every sensor
             and the distance of the last value from it
"""
import numpy as np

from .common import CAT_COLS, NUM_COLS, SEED
from .data import EVENTS, N_CLASSES

K = N_CLASSES
N_LAGS = 5
HALF_LIVES = (3, 10, 30)
NEVER_STEPS, NEVER_TIME = 300.0, 400.0   # "this event type has not happened yet"
MIN_TRAIN_PREFIX = 30                    # shortest prefix used as a training row


def _feature_names():
    names = {
        "lags": [f"lag{l}_{e}" for l in range(1, N_LAGS + 1) for e in EVENTS],
        "counts": [f"share{w}_{e}" for w in ("10", "50", "all") for e in EVENTS],
        "recency": [f"since_steps_{e}" for e in EVENTS] + [f"since_time_{e}" for e in EVENTS],
        "decay": [f"decay{h}_{e}" for h in HALF_LIVES for e in EVENTS],
        "gaps": ["gap_last", "gap_prev", "gap_mean5", "gap_mean20", "gap_mean_all", "gap_ratio5",
                 "gap_std20", "rate_last10"],
        "sensors": [f"{c}_{s}" for c in NUM_COLS for s in ("last", "mean5", "diff20", "slope10")]
                   + ["n_missing_last", "n_missing_10"],
        "context": [f"{c}_last" for c in CAT_COLS] + ["severity_mean10", "n_events", "timestamp"],
        "relative": [f"{c}_{s}" for s in ("own_level", "minus_own_level") for c in NUM_COLS],
    }
    return names


NAMES = _feature_names()
EXTRA_GROUPS = ["relative"]                                    # only used in one ablation
GROUPS = [g for g in NAMES if g not in EXTRA_GROUPS]           # the default feature set
ALL_NAMES = [n for g in GROUPS for n in NAMES[g]]
N_FEATURES = len(ALL_NAMES)
_starts = np.cumsum([0] + [len(NAMES[g]) for g in GROUPS])
GROUP_SLICES = {g: slice(_starts[i], _starts[i + 1]) for i, g in enumerate(GROUPS)}


# ------------------------------------------------------------------ building blocks

def rolling_sum(a, window):
    """Sum over the last `window` rows (fewer at the start). Row t uses rows <= t only."""
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    end = np.arange(1, len(a) + 1)
    return cs[end] - cs[np.maximum(0, end - window)]


def steps_and_time_since(events, times):
    """For every position and event type: steps and time since it last happened."""
    T = len(events)
    t = np.arange(T)
    hit = np.where(events[:, None] == np.arange(K), t[:, None], -1)
    last = np.maximum.accumulate(hit, axis=0)
    seen = last >= 0
    steps = np.where(seen, t[:, None] - last, NEVER_STEPS)
    time = np.where(seen, times[:, None] - times[np.maximum(last, 0)], NEVER_TIME)
    return steps, time


def decayed_counts(onehot, half_life):
    """Running count where each past event loses half of its weight every `half_life` events."""
    keep = 0.5 ** (1 / half_life)
    out, state = np.zeros_like(onehot), np.zeros(onehot.shape[1])
    for t, row in enumerate(onehot):
        state = keep * state + row
        out[t] = state
    return out * (1 - keep)


def window_mean(nums, w):
    """Mean over the last w events. Missing values are ignored; NaN if the window has no value."""
    n = rolling_sum((~np.isnan(nums)).astype(float), w)
    return np.where(n > 0, rolling_sum(np.nan_to_num(nums.astype(np.float64)), w) / np.maximum(n, 1), np.nan)


def _sensor_features(nums):
    T = len(nums)
    ok = ~np.isnan(nums)
    x = np.nan_to_num(nums.astype(np.float64))

    # least-squares slope over the last 10 events
    t = np.arange(T)[:, None] * ok
    n = np.maximum(rolling_sum(ok.astype(float), 10), 1)
    st, sx = rolling_sum(t.astype(float), 10), rolling_sum(x, 10)
    var = rolling_sum((t * t).astype(float), 10) - st ** 2 / n
    cov = rolling_sum(t * x, 10) - st * sx / n
    slope = np.where(var > 1e-9, cov / np.where(var > 1e-9, var, 1), np.nan)

    per_sensor = np.stack([nums, window_mean(nums, 5), window_mean(nums, 20) - window_mean(nums, T), slope], axis=2)
    missing = np.stack([(~ok).sum(1), rolling_sum((~ok).sum(1).astype(float), 10)], axis=1)
    return np.concatenate([per_sensor.reshape(T, -1), missing], axis=1)


def _gap_features(times):
    T = len(times)
    t = np.arange(T)
    gap = np.r_[0.0, np.diff(times)]             # the first event has no previous event
    n5, n20, n_all = (np.clip(t, 1, w) for w in (5, 20, T))
    m5, m20, m_all = rolling_sum(gap, 5) / n5, rolling_sum(gap, 20) / n20, np.cumsum(gap) / n_all
    std20 = np.sqrt(np.maximum(rolling_sum(gap ** 2, 20) / n20 - m20 ** 2, 0))
    rate10 = 10 / (times - times[np.maximum(0, t - 10)] + 1e-6)
    return np.stack([gap, np.r_[0.0, gap[:-1]], m5, m20, m_all, m5 / (m_all + 1e-6), std20, rate10], axis=1)


# ------------------------------------------------------------------ the feature table

def history_features(s, groups=None) -> np.ndarray:
    """(T, number of features) float32. Row t describes the prefix events[0..t]."""
    T = len(s)
    n = np.arange(1, T + 1)
    onehot = (s.events[:, None] == np.arange(K)).astype(np.float64)
    lags = np.zeros((T, N_LAGS, K))
    for l in range(min(N_LAGS, T)):
        lags[l:, l] = onehot[:T - l]
    parts = {
        "lags": lags.reshape(T, -1),
        "counts": np.concatenate([rolling_sum(onehot, w) / np.minimum(n, w)[:, None] for w in (10, 50, T)], 1),
        "recency": np.concatenate(steps_and_time_since(s.events, s.times), axis=1),
        "decay": np.concatenate([decayed_counts(onehot, h) for h in HALF_LIVES], axis=1),
        "gaps": _gap_features(s.times),
        "sensors": _sensor_features(s.nums),
        "context": np.column_stack([s.cats, rolling_sum(s.cats[:, :1].astype(float), 10)[:, 0] / np.minimum(n, 10),
                                    n, s.times]),
    }
    if groups and "relative" in groups:
        level = window_mean(s.nums, T)
        parts["relative"] = np.concatenate([level, s.nums - level], axis=1)
    return np.concatenate([parts[g] for g in groups or GROUPS], axis=1).astype(np.float32)


def training_table(seqs, per_seq=None, seed: int = SEED, groups=None):
    """Rows (prefix -> next event) from full histories.

    per_seq=None uses every prefix of at least MIN_TRAIN_PREFIX events; a number samples that many
    prefixes per history. groups=None is the default feature set.
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for s in seqs:
        cuts = np.arange(MIN_TRAIN_PREFIX, len(s))
        if per_seq is not None and per_seq < len(cuts):
            cuts = np.sort(rng.choice(cuts, size=per_seq, replace=False))
        X.append(history_features(s, groups)[cuts - 1])
        y.append(s.events[cuts])
    return np.concatenate(X), np.concatenate(y)


def validation_table(val, groups=None) -> np.ndarray:
    """One row per (history, cut) pair of the validation set, in the same order as val.y."""
    return np.concatenate([history_features(s, groups)[val.cut[val.idx == i] - 1]
                           for i, s in enumerate(val.seqs)])


def last_row_table(prefixes) -> np.ndarray:
    """One row per already-cut history (used for the test prefixes)."""
    return np.stack([history_features(s)[-1] for s in prefixes])


def select_groups(X, groups):
    """Keep only the columns that belong to the given feature groups."""
    return np.concatenate([X[:, GROUP_SLICES[g]] for g in groups], axis=1)
