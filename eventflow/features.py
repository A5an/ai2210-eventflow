"""Hand-made features of the history, for logistic regression and gradient boosting.

`history_features` returns one row per event. Row t uses only events 0..t, so it is what we know when we
have to predict event t+1. The groups can be switched off one by one:

  lags     : the last 5 events
  counts   : share of each event type in the last 10, last 50 and all events
  recency  : how many events and how much time ago each event type last happened
  decay    : event counts that lose half of their weight every 3, 10 or 30 events
  gaps     : time between events: the last gaps, short and long averages
  sensors  : last value, average of 5, average of 20 minus the long average, slope, missing values
  context  : severity, shift, operator, device, firmware, position, time
  relative : sensor values compared with the system's own average (tried, did not help)
"""
import numpy as np

from .common import SEED
from .data import N_CLASSES

GROUPS = ["lags", "counts", "recency", "decay", "gaps", "sensors", "context"]     # 264 features


def rolling_sum(x, window):
    """Sum over the last `window` rows, or over all rows so far at the start."""
    total = np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, axis=0)])
    end = np.arange(1, len(x) + 1)
    return total[end] - total[np.maximum(0, end - window)]


def rolling_mean(x, window):
    """Average over the last `window` rows without the missing values."""
    n = rolling_sum((~np.isnan(x)).astype(float), window)
    total = rolling_sum(np.nan_to_num(x.astype(float)), window)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def last_events(events):
    """The last 5 events, one-hot encoded."""
    one_hot = np.eye(N_CLASSES)[events]
    lags = np.zeros((len(events), 5, N_CLASSES))
    for j in range(5):
        lags[j:, j] = one_hot[:len(events) - j]
    return lags.reshape(len(events), -1)


def event_shares(events):
    one_hot, n = np.eye(N_CLASSES)[events], np.arange(1, len(events) + 1)
    return np.hstack([rolling_sum(one_hot, w) / np.minimum(n, w)[:, None] for w in (10, 50, len(events))])


def time_since(events, times):
    """Steps and time since each event type last happened (300 and 400 = not yet)."""
    t = np.arange(len(events))[:, None]
    last = np.maximum.accumulate(np.where(events[:, None] == np.arange(N_CLASSES), t, -1), axis=0)
    steps = np.where(last >= 0, t - last, 300)
    time = np.where(last >= 0, times[:, None] - times[last], 400)
    return np.hstack([steps, time])


def fading_counts(events):
    out = np.zeros((len(events), 3, N_CLASSES))
    for j, half_life in enumerate((3, 10, 30)):
        keep, count = 0.5 ** (1 / half_life), np.zeros(N_CLASSES)
        for t, event in enumerate(events):
            count = keep * count
            count[event] += 1
            out[t, j] = count * (1 - keep)
    return out.reshape(len(events), -1)


def gap_features(times):
    t = np.arange(len(times))
    gap = np.r_[0, np.diff(times)]
    mean5, mean20 = (rolling_sum(gap, w) / np.clip(t, 1, w) for w in (5, 20))
    mean_all = np.cumsum(gap) / np.maximum(t, 1)
    std20 = np.sqrt(np.maximum(rolling_sum(gap ** 2, 20) / np.clip(t, 1, 20) - mean20 ** 2, 0))
    rate10 = 10 / (times - times[np.maximum(0, t - 10)] + 1e-6)
    previous_gap = np.r_[0, gap[:-1]]
    return np.column_stack([gap, previous_gap, mean5, mean20, mean_all, mean5 / (mean_all + 1e-6), std20, rate10])


def slope(x, window=10):
    """Slope of a straight line through the last 10 values (least squares)."""
    ok = ~np.isnan(x)
    x, t = np.nan_to_num(x.astype(float)), np.arange(len(x))[:, None] * ok
    n = np.maximum(rolling_sum(ok.astype(float), window), 1)
    sum_t, sum_x = rolling_sum(t.astype(float), window), rolling_sum(x, window)
    var = rolling_sum((t * t).astype(float), window) - sum_t ** 2 / n
    cov = rolling_sum(t * x, window) - sum_t * sum_x / n
    var[var < 1e-9] = np.nan                         # fewer than two values: no slope
    return cov / var


def sensor_features(nums):
    trend = rolling_mean(nums, 20) - rolling_mean(nums, len(nums))
    per_sensor = np.stack([nums, rolling_mean(nums, 5), trend, slope(nums)], axis=2)
    missing = np.isnan(nums).sum(axis=1).astype(float)
    return np.column_stack([per_sensor.reshape(len(nums), -1), missing, rolling_sum(missing, 10)])


def context_features(h):
    n = np.arange(1, len(h) + 1)
    mean_severity = rolling_sum(h.cats[:, 0].astype(float), 10) / np.minimum(n, 10)
    return np.column_stack([h.cats, mean_severity, n, h.times])


def relative_features(nums):
    own_level = rolling_mean(nums, len(nums))
    return np.hstack([own_level, nums - own_level])


def history_features(h, groups=GROUPS):
    parts = {
        "lags": last_events(h.events),
        "counts": event_shares(h.events),
        "recency": time_since(h.events, h.times),
        "decay": fading_counts(h.events),
        "gaps": gap_features(h.times),
        "sensors": sensor_features(h.nums),
        "context": context_features(h),
        "relative": relative_features(h.nums),
    }
    return np.hstack([parts[g] for g in groups]).astype(np.float32)


def feature_table(histories, cuts, groups=GROUPS):
    """One row per (history, cut): what we know after the first `cut` events."""
    return np.concatenate([history_features(h, groups)[c - 1] for h, c in zip(histories, cuts)])


def training_cuts(histories, per_history=None):
    """Cuts for training rows: every cut from 30 on, or a random sample of them for each history."""
    cuts = [np.arange(30, len(h)) for h in histories]
    if per_history is None:
        return cuts
    rng = np.random.default_rng(SEED)
    return [np.sort(rng.choice(c, per_history, replace=False)) for c in cuts]
