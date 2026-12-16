"""Data analysis: the numbers of Section 2 of the report. Writes results/eda_summary.txt.

No test labels are used. Everything about the next event is measured on the train part only.
The plots are in plots.py (Figure 1).

Run:  python -m eventflow.eda
"""
from collections import defaultdict

import numpy as np
from scipy.stats import ks_2samp

from .common import RESULTS_DIR, SEED
from .data import CAT_COLS, EVENTS, MAX_CUT, MIN_CUT, N_CLASSES, NUM_COLS, load_data, read_events

LINES = []


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def lengths(d):
    """Were the test prefixes cut at a random point, or 30 events before the end?"""
    train, test = np.array([len(h) for h in d.full]), np.array([len(h) for h in d.test.histories])
    say(f"{len(train)} training histories with {train.min()} to {train.max()} events, {train.sum()} events in total")
    say(f"{len(test)} test prefixes with {test.min()} to {test.max()} events")
    say(f"local split: {len(d.train)} train, {len(d.val.histories)} validation, {len(d.val.y)} validation predictions")
    rng = np.random.default_rng(SEED)
    random_cut = np.array([rng.integers(MIN_CUT, min(MAX_CUT, n - 1) + 1) for n in train])
    say("\nAre the test lengths distributed like ... (Kolmogorov-Smirnov test)")
    say(f"  training length minus 30:    p = {ks_2samp(test, train - 30).pvalue:.2f}")
    say(f"  one random cut per history:  p = {ks_2samp(test, random_cut).pvalue:.1e}")


def event_shares(train):
    events = np.concatenate([h.events for h in train])
    share = np.bincount(events) / len(events)
    say("\nShare of every event:")
    for i in np.argsort(-share):
        say(f"  {EVENTS[i]:<20} {share[i]:.3f}")
    repeats = np.concatenate([h.events[1:] == h.events[:-1] for h in train])
    say(f"share of events that repeat the last one: {repeats.mean():.3f}")


def information(last, following, column):
    """How much does a column tell us about the next event, if we already know the last one? (millinats)"""
    n = np.zeros((N_CLASSES, column.max() + 1, N_CLASSES))
    np.add.at(n, (last, column, following), 1)
    p = n / n.sum()
    with np.errstate(all="ignore"):
        ratio = p * p.sum((1, 2), keepdims=True) / (p.sum(2, keepdims=True) * p.sum(1, keepdims=True))
        return 1000 * np.nansum(p * np.log(ratio))


def context_columns(train):
    last = np.concatenate([h.events[:-1] for h in train])
    following = np.concatenate([h.events[1:] for h in train])
    rng = np.random.default_rng(SEED)
    say("\nWhat does each context column add to the last event? (millinats, in brackets: a shuffled column)")
    for j, name in enumerate(CAT_COLS):
        column = np.concatenate([h.cats[:-1, j] for h in train])
        if name in ("device_family", "firmware_channel"):      # one value per system, so we shuffle systems
            values = rng.permutation([h.cats[0, j] for h in train])
            shuffled = np.repeat(values, [len(h) - 1 for h in train])
        else:
            shuffled = rng.permutation(column)
        say(f"  {name:<18} {information(last, following, column):.2f}  "
            f"({information(last, following, shuffled):.2f})")


def ngram_log_loss(train, held_out, order, strength=8):
    """Predict the next event by counting what followed the last `order` events in training.

    Rare patterns lean on shorter ones: the prediction of the shorter pattern counts like 8 examples.
    """
    counts = defaultdict(lambda: np.zeros(N_CLASSES))
    for h in train:
        events = h.events.tolist()
        for t in range(order, len(events)):
            for n in range(order + 1):
                counts[tuple(events[t - n:t])][events[t]] += 1
    losses = []
    for h in held_out:
        events = h.events.tolist()
        for t in range(MIN_CUT, len(events)):
            p = np.full(N_CLASSES, 1 / N_CLASSES)
            for n in range(order + 1):
                c = counts.get(tuple(events[t - n:t]), np.zeros(N_CLASSES))
                p = (c + strength * p) / (c.sum() + strength)
            losses.append(-np.log(p[events[t]]))
    return np.mean(losses)


def sensors(train):
    x = np.concatenate([h.nums for h in train])
    events = np.concatenate([h.events for h in train])
    missing = np.isnan(x)
    by_event = [missing[events == k].any(axis=1).mean() for k in range(N_CLASSES)]
    after_missing = np.concatenate([np.isnan(h.nums[1:])[np.isnan(h.nums[:-1])] for h in train])
    say(f"\nRows with a missing sensor value: {missing.any(axis=1).mean():.3f}, "
        f"by event type {min(by_event):.3f} to {max(by_event):.3f}")
    say(f"P(missing) is at most {missing.mean(axis=0).max():.3f} per sensor, "
        f"and {after_missing.mean():.3f} if the value before is missing too")

    say("\nShare of wrong readings (more than 6 robust standard deviations from the median of the system):")
    far = []
    for h in train:
        distance = np.abs(h.nums - np.nanmedian(h.nums, axis=0))
        far.append(distance > 6 * (1.4826 * np.nanmedian(distance, axis=0) + 1e-6))
    for name, share in zip(NUM_COLS, np.concatenate(far).mean(axis=0)):
        say(f"  {name:<20} {share:.4f}")

    say("\nCorrelation of the second probes with the first ones:")
    for a, b in (("temperature_reading", "temp_probe_b"), ("vibration_reading", "vibration_probe_b")):
        pair = x[:, [NUM_COLS.index(a), NUM_COLS.index(b)]]
        say(f"  {b:<18} r = {np.corrcoef(pair[~np.isnan(pair).any(axis=1)].T)[0, 1]:.2f}")


def main():
    d = load_data()
    lengths(d)
    event_shares(d.train)
    raw = read_events("train")
    subsystems = raw.groupby("event_type").subsystem.nunique().max()
    say(f"different subsystems per event type: {subsystems} (so we drop this column)")
    context_columns(d.train)
    say("\nLog loss of a model that counts patterns of the last n events:")
    for order in range(5):
        say(f"  n = {order}: {ngram_log_loss(d.train, d.val.histories, order):.4f}")
    sensors(d.train)
    gaps = np.concatenate([np.diff(h.times) for h in d.train])
    say(f"\nTime gaps: mean {gaps.mean():.2f}, median {np.median(gaps):.2f}, maximum {gaps.max():.2f}")
    (RESULTS_DIR / "eda_summary.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
