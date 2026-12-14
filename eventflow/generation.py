"""Part C - generative event-sequence analysis.

Generator
---------
A reduced GRU that only sees event types and time gaps (measurements are not available for future
steps). It has two heads: P(next event | history) and P(next gap bin | history, next event).
It is trained on the train-part only.

Procedure
---------
* Prefixes: all 1,300 validation histories, each cut 30 events before its end. This gives prefix
  lengths of 90..220, the same as the test set, and leaves 30 real events to compare with.
* From each prefix we draw 10 continuations of 30 events by ancestral sampling: sample the next event
  from the predicted probabilities, sample a gap bin for that event, pick a random training gap from
  that bin, append both, repeat. There is no greedy decoding.
* Reference generators: "unigram" (independent events with training frequencies) and "markov" (next
  event depends only on the current one).

Fair comparison
---------------
JS divergence between two samples is never zero, even if both come from the same source, and it
gets smaller with more data. So every number compares two sets of the SAME size: we split the
histories into halves A and B and compare the continuations of A with the REAL continuations of B.
For the row "real" the continuations of A are the real ones: this is the best score a perfect
generator could get.

Run:  python -m eventflow.generation
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from .baselines import transition_table
from .common import ARTIFACT_DIR, RESULTS_DIR, SEED, set_seed
from .data import EVENTS, N_CLASSES, load_data
from .deep import INPUT_SLICES, N_GAP_BINS, N_NUMERIC, Batchable, DeepConfig, get_device, predict_val, train_model
from .evaluate import score_on_validation

K = N_CLASSES
HORIZON = 30
N_SAMPLES = 10
TEMPERATURES = (0.8, 1.0, 1.2)
N_SPLITS = 20        # random halves A / B
LAGS = np.arange(1, 26)


# ------------------------------------------------------------------ generators

def train_generator(d):
    cfg = DeepConfig(arch="gru", inputs=("gaps",), gap_head=True)
    model, scaler, _ = train_model(cfg, d.tr, d.cat_sizes, d.val)
    proba = predict_val(model, Batchable(d.val.seqs, scaler, get_device()), d.val)
    score_on_validation("C", "gru-generator", "events + gaps only, with gap head", proba, d.val)
    return model.cpu().eval(), scaler


def gap_pool(train_seqs, scaler):
    """Training gaps grouped by bin, so that sampled gaps have a realistic shape inside each bin."""
    gaps = np.concatenate([np.diff(s.times) for s in train_seqs])
    bins = scaler.gap_bin(gaps)
    return [gaps[bins == b] for b in range(N_GAP_BINS)]


@torch.no_grad()
def rollout(model, scaler, pool, prefixes, temperature, seed):
    """Sample N_SAMPLES continuations per prefix. Returns events and gaps, both (prefixes, samples, HORIZON)."""
    gen, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    cpu = torch.device("cpu")
    data = Batchable(prefixes, scaler, cpu)
    # read every prefix once; the hidden state after its last event summarises the history
    h, state = [], []
    for i, s in enumerate(prefixes):
        out, st = model.hidden(data.ev[i:i + 1, :len(s)], data.cats[i:i + 1, :len(s)], data.num[i:i + 1, :len(s)])
        h.append(out[:, -1])
        state.append(st)
    h = torch.cat(h).repeat_interleave(N_SAMPLES, dim=0)
    state = torch.cat(state, dim=1).repeat_interleave(N_SAMPLES, dim=1)
    n_seen = np.repeat([len(s) for s in prefixes], N_SAMPLES)
    B = len(n_seen)
    events, gaps = np.zeros((B, HORIZON), np.int64), np.zeros((B, HORIZON))
    for step in range(HORIZON):
        ev = torch.multinomial(torch.softmax(model.head(h) / temperature, -1), 1, generator=gen)[:, 0]
        b = torch.multinomial(torch.softmax(model.gap_logits(h, ev), -1), 1, generator=gen)[:, 0].numpy()
        gap = np.array([pool[j][int(u * len(pool[j]))] for j, u in zip(b, rng.random(B))])
        events[:, step], gaps[:, step] = ev.numpy(), gap
        num = np.zeros((B, 1, N_NUMERIC), np.float32)
        num[:, 0, INPUT_SLICES["gaps"]] = scaler.scale_gap(gap)[:, None]
        num[:, 0, INPUT_SLICES["position"]] = ((n_seen + step) / 250.0)[:, None]
        cats = torch.zeros(B, 1, data.cats.shape[2], dtype=torch.long)
        out, state = model.hidden(ev[:, None], cats, torch.from_numpy(num), state)
        h = out[:, 0]
    shape = (len(prefixes), N_SAMPLES, HORIZON)
    return events.reshape(shape), gaps.reshape(shape)


def unigram_rollout(train_seqs, n, rng):
    freq = np.bincount(np.concatenate([s.events for s in train_seqs]), minlength=K)
    return rng.choice(K, size=(n, N_SAMPLES, HORIZON), p=freq / freq.sum())


def markov_rollout(train_seqs, last_events, rng):
    cum = np.cumsum(transition_table(train_seqs), axis=1)
    cur = np.repeat(last_events, N_SAMPLES)
    out = np.zeros((len(cur), HORIZON), np.int64)
    for h in range(HORIZON):
        cur = np.minimum((rng.random(len(cur))[:, None] > cum[cur]).sum(1), K - 1)
        out[:, h] = cur
    return out.reshape(len(last_events), N_SAMPLES, HORIZON)


# ------------------------------------------------------------------ sequence statistics
# x is always an integer array (number of sequences, HORIZON)

def ngram_ids(x, n):
    """Every n-gram of every row as one integer (exact up to n = 16, a 64-bit hash after that)."""
    out = np.zeros((len(x), x.shape[1] - n + 1), np.uint64)
    for j in range(n):
        out = out * np.uint64(K + 1 if n <= 16 else 1000003) + (x[:, j:x.shape[1] - n + 1 + j] + 1).astype(np.uint64)
    return out


def js_of_ids(a, b):
    """Jensen-Shannon divergence (bits) between the frequencies of two sets of symbols."""
    u, inv = np.unique(np.concatenate([a.ravel(), b.ravel()]), return_inverse=True)
    pa = np.bincount(inv[:a.size], minlength=len(u)) / a.size
    pb = np.bincount(inv[a.size:], minlength=len(u)) / b.size
    return float(jensenshannon(pa, pb, base=2) ** 2)


def run_lengths(x):
    """Lengths of bursts of the same event."""
    out = []
    for row in x:
        edges = np.flatnonzero(np.diff(row)) + 1
        out.append(np.diff(np.r_[0, edges, len(row)]))
    return np.concatenate(out)


def recurrence(x):
    """P(event at step i + lag is the same type as at step i), for every lag."""
    return np.array([(x[:, lag:] == x[:, :-lag]).mean() for lag in LAGS])


def window_stats(x):
    """Per-sequence summary used by the classifier test: counts, repeats at several lags, bursts."""
    counts = (x[:, :, None] == np.arange(K)).sum(1)
    halves = np.abs((x[:, :15, None] == np.arange(K)).sum(1) - (x[:, 15:, None] == np.arange(K)).sum(1)).sum(1)
    repeats = np.stack([(x[:, lag:] == x[:, :-lag]).mean(1) for lag in (1, 2, 3, 5, 8, 12, 16)], axis=1)
    longest = np.array([run_lengths(r[None]).max() for r in x])
    return np.column_stack([counts, counts.max(1), (counts > 0).sum(1), halves, repeats, longest])


def longest_training_match(x, train_seqs):
    """For every sequence: length of its longest piece that appears word for word in a training history."""
    T = max(len(s) for s in train_seqs)
    train = np.full((len(train_seqs), T), K + 5, np.int64)
    for i, s in enumerate(train_seqs):
        train[i, :len(s)] = s.events
    best = np.zeros(len(x), int)
    for n in range(1, HORIZON + 1):
        ids = ngram_ids(train, n)
        ok = np.arange(ids.shape[1])[None] + n <= np.array([len(s) for s in train_seqs])[:, None]
        found = np.isin(ngram_ids(x, n), np.unique(ids[ok])).any(axis=1)
        best[found] = n
    return best


# ------------------------------------------------------------------ diagnostics

PAIR_STATS = {
    "js_events": lambda a, b: js_of_ids(a, b),
    "js_bigrams": lambda a, b: js_of_ids(ngram_ids(a, 2), ngram_ids(b, 2)),
    "js_trigrams": lambda a, b: js_of_ids(ngram_ids(a, 3), ngram_ids(b, 3)),
    "js_bursts": lambda a, b: js_of_ids(np.minimum(run_lengths(a), 10), np.minimum(run_lengths(b), 10)),
    "recurrence_gap": lambda a, b: float(np.abs(recurrence(a) - recurrence(b))[LAGS >= 5].mean()),
    "ks_dominant_share": lambda a, b: float(ks_2samp((a[:, :, None] == np.arange(K)).sum(1).max(1),
                                                     (b[:, :, None] == np.arange(K)).sum(1).max(1)).statistic),
    "js_events_steps_1_10": lambda a, b: js_of_ids(a[:, :10], b[:, :10]),
    "js_events_steps_21_30": lambda a, b: js_of_ids(a[:, 20:], b[:, 20:]),
}


def halves(n):
    rng = np.random.default_rng(SEED)
    for s in range(N_SPLITS):
        perm = rng.permutation(n)
        yield s, perm[:n // 2], perm[n // 2:2 * (n // 2)]


def classifier_auc(x, real):
    """Can a random forest tell generated from real continuations? 0.5 = no, 1.0 = always."""
    X = np.concatenate([window_stats(x), window_stats(real)])
    y = np.r_[np.ones(len(x)), np.zeros(len(real))]
    order = np.random.default_rng(SEED).permutation(len(y))
    clf = RandomForestClassifier(400, min_samples_leaf=10, random_state=SEED, n_jobs=-1)
    p = cross_val_predict(clf, X[order], y[order], cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(y[order], p))


def own_future(gen, future, rng):
    """JS between the 10 samples of a prefix (pooled) and (a) the future of the same prefix,
    (b) the future of a random other prefix. Returns (a, b - a)."""
    def js(h, f):
        a, b = (np.bincount(v.ravel(), minlength=K) + 0.5 for v in (h, f))
        return jensenshannon(a / a.sum(), b / b.sum(), base=2) ** 2
    other = np.roll(rng.permutation(len(gen)), 1)
    order = np.roll(other, -1)
    own = np.array([js(gen[i], future[i]) for i in range(len(gen))])
    cross = np.array([js(gen[i], future[j]) for i, j in zip(order, other)])
    return float(own.mean()), float(cross.mean() - own.mean())


def diagnose(name, gen, real, train_seqs, gaps=None, real_gaps=None):
    """All diagnostics of one generator. gen: (P, S, HORIZON); real: (P, HORIZON)."""
    row = dict(generator=name)
    for stat, f in PAIR_STATS.items():
        row[stat] = np.mean([f(gen[A, s % gen.shape[1]], real[B]) for s, A, B in halves(len(real))])
    first = gen[:, 0]
    row["classifier_auc"] = classifier_auc(first, real) if name != "real" else 0.5
    if gen.shape[1] > 1:
        rng = np.random.default_rng(SEED)
        row["js_own_future"], row["prefix_gain"] = own_future(gen[:, 1:], real, rng)
        # what we would see if the generator were the true process: one of its own samples as "future"
        row["js_own_future_if_true"], _ = own_future(gen[:, 1:], first, rng)
        row["duplicate_rate"] = float(np.mean([1 - len(np.unique(g, axis=0)) / len(g) for g in gen]))
    row["distinct_4grams"] = len(np.unique(ngram_ids(first, 4))) / ngram_ids(first, 4).size
    match = longest_training_match(first, train_seqs)
    row["longest_training_match"] = float(match.mean())
    row["copies_of_training_window"] = float((match == HORIZON).mean())
    if gaps is not None:
        pairs = [(gaps[A, s % gaps.shape[1]], real_gaps[B]) for s, A, B in halves(len(real))]
        row["gap_wasserstein"] = np.mean([wasserstein_distance(a.ravel(), b.ravel()) for a, b in pairs])
        row["gap_ks"] = np.mean([ks_2samp(a.ravel(), b.ravel()).statistic for a, b in pairs])
        row["duration_ks"] = np.mean([ks_2samp(a.sum(1), b.sum(1)).statistic for a, b in pairs])
        row["gap_mean"] = float(gaps.mean())
    return row


# ------------------------------------------------------------------ main

def example_prefixes(prefixes):
    """First history (by id) that ends with each of these events. A fixed rule, no cherry-picking."""
    last = [EVENTS[s.events[-1]] for s in prefixes]
    return [last.index(e) for e in ("RECOVERY", "COOLING_FAULT", "VIBRATION_WARNING")]


def write_examples(prefixes, real, gen):
    short = lambda x: " ".join(EVENTS[e][:9] for e in x)
    lines = [f"Generator: GRU (events + gaps), temperature 1.0. First 12 of {HORIZON} steps, 3 of {N_SAMPLES} samples."]
    for i in example_prefixes(prefixes):
        s = prefixes[i]
        lines += ["", f"=== history {s.sid}, {len(s)} observed events, ends with: {short(s.events[-5:])}",
                  f"  REAL : {short(real[i][:12])}"]
        lines += [f"  GEN{j + 1} : {short(gen[i, j, :12])}" for j in range(3)]
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "generation_examples.txt").write_text(text)
    print(text)


def main():
    set_seed()
    d = load_data()
    model, scaler = train_generator(d)
    pool = gap_pool(d.tr, scaler)
    prefixes = [s.prefix(len(s) - HORIZON) for s in d.val.seqs]
    real = np.stack([s.events[-HORIZON:] for s in d.val.seqs])
    real_gaps = np.stack([np.diff(s.times)[-HORIZON:] for s in d.val.seqs])

    samples = {f"gru T={T}": rollout(model, scaler, pool, prefixes, T, SEED + i) for i, T in enumerate(TEMPERATURES)}
    rng = np.random.default_rng(SEED)
    samples["markov"] = (markov_rollout(d.tr, np.array([s.events[-1] for s in prefixes]), rng), None)
    samples["unigram"] = (unigram_rollout(d.tr, len(prefixes), rng), None)

    rows = [diagnose(name, ev, real, d.tr, gp, real_gaps) for name, (ev, gp) in samples.items()]
    rows.append(diagnose("real", real[:, None], real, d.tr, real_gaps[:, None], real_gaps))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "generation_diagnostics.csv", index=False, float_format="%.4f")
    print(table.set_index("generator").T.round(4).to_string())

    curves = {name: recurrence(ev.reshape(-1, HORIZON)).round(4).tolist() for name, (ev, _) in samples.items()}
    curves["real"] = recurrence(real).round(4).tolist()
    (RESULTS_DIR / "generation_recurrence.json").write_text(json.dumps(dict(lags=LAGS.tolist(), **curves)))
    ev, gp = samples["gru T=1.0"]
    write_examples(prefixes, real, ev)
    np.savez_compressed(ARTIFACT_DIR / "generated.npz", real=real, real_gaps=real_gaps, gru=ev, gru_gaps=gp,
                        markov=samples["markov"][0], unigram=samples["unigram"][0],
                        ids=np.array([s.sid for s in prefixes]))
    torch.save(model.state_dict(), ARTIFACT_DIR / "generator.pt")


if __name__ == "__main__":
    main()
