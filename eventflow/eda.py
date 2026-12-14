"""Part A - exploratory data analysis. Prints and saves the key numbers used in the report.

Only the training file and the test PREFIXES are read (no test labels). Everything that describes the
relation between history and next event uses the train-part only.

Run:  python -m eventflow.eda
Outputs: results/eda_summary.txt, results/eda_numbers.json (Figure 1 is made by eventflow/plots.py)
"""
import json
from collections import defaultdict

import numpy as np
from scipy.stats import ks_2samp

from .common import CAT_COLS, MAX_PREFIX, MIN_PREFIX, NUM_COLS, RESULTS_DIR, SEED
from .data import EVENTS, N_CLASSES, load_data, read_events


def conditional_information(cur, nxt, c):
    """I(next event; c | current event) in millinats: what does column c add to the current event?"""
    J = np.zeros((N_CLASSES, c.max() + 1, N_CLASSES))
    np.add.at(J, (cur, c, nxt), 1)
    p = J / J.sum()
    with np.errstate(all="ignore"):
        ratio = p * p.sum((1, 2), keepdims=True) / (p.sum(2, keepdims=True) * p.sum(1, keepdims=True))
        return 1000 * np.nansum(p * np.log(ratio))


def ngram_log_loss(train, held_out, order, alpha=8.0):
    """Log loss of an n-gram model that backs off to shorter patterns when a pattern is rare."""
    counts = [defaultdict(lambda: np.zeros(N_CLASSES)) for _ in range(order + 1)]
    for s in train:
        e = s.events.tolist()
        for t in range(order, len(e)):
            for m in range(order + 1):
                counts[m][tuple(e[t - m:t])][e[t]] += 1
    nll = []
    for s in held_out:
        e = s.events.tolist()
        for t in range(MIN_PREFIX, len(e)):
            p = np.full(N_CLASSES, 1 / N_CLASSES)
            for m in range(order + 1):
                c = counts[m].get(tuple(e[t - m:t]))
                if c is not None:
                    p = (c + alpha * p) / (c.sum() + alpha)
            nll.append(-np.log(p[e[t]]))
    return float(np.mean(nll))


def spike_share(seqs, j):
    """Share of readings more than 6 robust standard deviations from the median of their own system."""
    far = []
    for s in seqs:
        v = s.nums[:, j].astype(float)
        med = np.nanmedian(v)
        mad = 1.4826 * np.nanmedian(np.abs(v - med)) + 1e-6
        far.append(np.nan_to_num(np.abs(v - med) / mad) > 6)
    return float(np.concatenate(far).mean())


def main():
    d = load_data()
    tr = d.tr
    lines, num = [], {}
    say = lambda s="": (print(s, flush=True), lines.append(s))

    raw = read_events("train")
    n_tr, n_te = np.array([len(s) for s in d.full]), np.array([len(s) for s in d.te])
    say(f"training histories {len(d.full)} ({len(raw)} events), length {n_tr.min()}-{n_tr.max()}, "
        f"median {np.median(n_tr):.0f}")
    say(f"test prefixes {len(d.te)}, length {n_te.min()}-{n_te.max()}, median {np.median(n_te):.0f}")
    say(f"local split: {len(tr)} train-part, {len(d.val.seqs)} validation histories, {len(d.val.y)} scored cuts")

    rng = np.random.default_rng(SEED)
    one_cut = np.array([rng.integers(MIN_PREFIX, min(MAX_PREFIX, n - 1) + 1) for n in n_tr])
    a, b = ks_2samp(n_te, n_tr - 30), ks_2samp(n_te, one_cut)
    say("\nHow do test prefix lengths compare (Kolmogorov-Smirnov)?")
    say(f"  with training length minus 30   : D={a.statistic:.3f}, p={a.pvalue:.2f}")
    say(f"  with one random cut per history : D={b.statistic:.3f}, p={b.pvalue:.1e}")
    num.update(ks_minus30_p=a.pvalue, ks_random_p=b.pvalue)

    ev = np.concatenate([s.events for s in tr])
    share = np.bincount(ev, minlength=N_CLASSES) / len(ev)
    say("\nEvent shares (train-part):")
    for i in np.argsort(-share):
        say(f"  {EVENTS[i]:<20} {share[i]:.3f}")
    per_event = raw.groupby("event_type").subsystem.nunique().max()
    say(f"\nsubsystems per event type (max): {per_event}  -> subsystem is a copy of the event type, we drop it")

    cur, nxt = np.concatenate([s.events[:-1] for s in tr]), np.concatenate([s.events[1:] for s in tr])
    say(f"share of events that repeat the previous event: {np.mean(cur == nxt):.3f}")
    num["repeat_share"] = np.mean(cur == nxt)
    say("\nWhat does each context column add to the current event? (millinats; second value = shuffled column)")
    for j, name in enumerate(CAT_COLS):
        c = np.concatenate([s.cats[:-1, j] for s in tr])
        if name in ("device_family", "firmware_channel"):      # constant per system: shuffle systems
            perm = rng.permutation(len(tr))
            null = np.concatenate([np.full(len(s) - 1, tr[perm[i]].cats[0, j]) for i, s in enumerate(tr)])
        else:
            null = rng.permutation(c)
        x, x0 = conditional_information(cur, nxt, c), conditional_information(cur, nxt, null)
        say(f"  {name:<18} {x:5.2f}   ({x0:.2f})")
        num[f"info_{name}"], num[f"info_{name}_null"] = x, x0

    say("\nShort patterns: n-gram models with back-off (log loss on the validation histories)")
    for order in (0, 1, 2, 3, 4):
        num[f"ngram_{order}"] = ngram_log_loss(tr, d.val.seqs, order)
        say(f"  last {order} events: {num[f'ngram_{order}']:.4f}")

    x = np.concatenate([s.nums for s in tr])
    miss = np.isnan(x)
    by_event = np.array([miss[ev == k].any(1).mean() for k in range(N_CLASSES)])
    same = np.concatenate([np.r_[False, np.ones(len(s) - 1, bool)] for s in tr])
    after = miss[1:][same[1:]][miss[:-1][same[1:]]].mean()
    say(f"\nMissing sensor values: {miss.mean(0).min():.3f}-{miss.mean(0).max():.3f} per channel, "
        f"{miss.any(1).mean():.3f} of rows have at least one")
    say(f"  by event type: {by_event.min():.3f}-{by_event.max():.3f} of rows; "
        f"P(missing | previous value missing) = {after:.3f}  -> missing at random, not in bursts")
    num.update(missing_rows=miss.any(1).mean(), missing_by_event_min=by_event.min(),
               missing_by_event_max=by_event.max())
    spikes = np.array([spike_share(tr, j) for j in range(len(NUM_COLS))])
    say("Spikes (more than 6 robust SDs from the system's own median), share of readings:")
    say("  " + ", ".join(f"{c} {v:.4f}" for c, v in zip(NUM_COLS, spikes) if v > 1e-4))
    num.update(spike_min=spikes[spikes > 1e-4].min(), spike_max=spikes.max(), spike_channels=int((spikes > 1e-4).sum()))
    r = lambda p, q: np.corrcoef(x[~miss[:, [p, q]].any(1)][:, [p, q]].T)[0, 1]
    for p, q in (("temperature_reading", "temp_probe_b"), ("vibration_reading", "vibration_probe_b")):
        v = r(NUM_COLS.index(p), NUM_COLS.index(q))
        num[f"corr_{q}"] = v
        say(f"redundant pair {p} / {q}: r = {v:.2f}")
    gaps = np.concatenate([np.diff(s.times) for s in tr])
    say(f"\nTime gaps: mean {gaps.mean():.2f}, median {np.median(gaps):.2f}, max {gaps.max():.2f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "eda_summary.txt").write_text("\n".join(lines) + "\n")
    (RESULTS_DIR / "eda_numbers.json").write_text(json.dumps({k: float(v) for k, v in num.items()}, indent=2))


if __name__ == "__main__":
    main()
