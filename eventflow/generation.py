"""Generating event sequences and checking how real they look.

Generator: a GRU that reads only event types and time gaps, because sensor values do not exist for future
events. It predicts the next event and then the time gap after it.

We cut every validation history 30 events before its end and let the model continue it 10 times. Each
next event is drawn at random from the predicted probabilities. Two simple generators are the reference:
"markov" (the next event depends only on the last one) and "unigram" (independent events).

Fair comparison: two samples are never exactly equal, even from the same source. So we split the histories
into halves A and B and compare the sequences generated for A with the REAL sequences of B. The row "real"
does the same with real sequences of A. This is the best score that a perfect generator could get.

Run:  python -m eventflow.generation
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from .baselines import transition_table
from .common import OUTPUT_DIR, RESULTS_DIR, SEED, score
from .data import EVENTS, N_CLASSES, load_data
from .deep import N_GAP_BINS, Config, EventModel, Tensors, cross_entropy, predict, train_model
from .sequence_stats import (burst_lengths, chance_after, classifier_auc, count_events, js_divergence,
                             longest_copied_piece, ngrams, same_event_again)

HORIZON = 30          # events to generate
N_SAMPLES = 10        # continuations of every history


# ------------------------------------------------------------------ generators

class Generator(EventModel):
    """The GRU with a second output: the bin of the next time gap, if we know the next event."""

    def __init__(self, cfg, cat_sizes):
        super().__init__(cfg, cat_sizes)
        d = cfg.d_model
        self.next_event = nn.Embedding(N_CLASSES + 1, d)
        self.gap_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_GAP_BINS))

    def gap_scores(self, h, next_event):
        return self.gap_head(torch.cat([h, self.next_event(next_event)], dim=-1))

    def loss(self, batch):
        h, _ = self.hidden(batch.events, batch.cats, batch.nums)
        return (cross_entropy(self.head(h), batch.target, batch.use)
                + cross_entropy(self.gap_scores(h, batch.target), batch.gap, batch.use))


def train_generator(d):
    cfg = Config("gru", d_model=256, layers=2, dropout=0.3, lr=0.002, batch=64, epochs=20, inputs=("gaps",))
    model, scaler, _ = train_model(cfg, d.train, d.cat_sizes, d.val, Generator)
    score("gru-generator", "final", predict(model, Tensors(d.val.histories, scaler, cfg.inputs), d.val), d.val)
    return model.cpu().eval(), scaler


def gaps_by_bin(histories, scaler):
    gaps = np.concatenate([np.diff(h.times) for h in histories])
    bins = scaler.gap_bin(gaps)
    return [gaps[bins == b] for b in range(N_GAP_BINS)]


@torch.no_grad()
def generate(model, scaler, pool, prefixes, temperature, seed, n_samples=N_SAMPLES, horizon=HORIZON):
    """Continue every prefix. Returns events and time gaps, both (prefixes, samples, steps)."""
    generator, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    # read every prefix once: h = summary of the history, state = memory of the GRU
    h, state = [], []
    for prefix in prefixes:
        x = Tensors([prefix], scaler, model.cfg.inputs, "cpu")
        out, memory = model.hidden(x.events, x.cats, x.nums)
        h.append(out[:, -1].repeat_interleave(n_samples, dim=0))
        state.append(memory.repeat_interleave(n_samples, dim=1))
    h, state = torch.cat(h), torch.cat(state, dim=1)
    position = np.repeat([len(p) for p in prefixes], n_samples)
    events, gaps = [], []
    for step in range(horizon):
        # 1. draw the next event, 2. draw the bin of its time gap, 3. take a random training gap from this bin
        event = torch.multinomial((model.head(h) / temperature).softmax(-1), 1, generator=generator)[:, 0]
        bins = torch.multinomial(model.gap_scores(h, event).softmax(-1), 1, generator=generator)[:, 0]
        gap = np.array([pool[b][int(u * len(pool[b]))] for b, u in zip(bins, rng.random(len(bins)))])
        events.append(event.numpy())
        gaps.append(gap)
        # 4. give the new event to the model
        nums = np.column_stack([scaler.scale_gap(gap), (position + step) / 250]).astype(np.float32)
        out, state = model.hidden(event[:, None], None, torch.from_numpy(nums)[:, None], state)
        h = out[:, 0]
    shape = (len(prefixes), n_samples, horizon)
    return np.stack(events, axis=1).reshape(shape), np.stack(gaps, axis=1).reshape(shape)


def generate_markov(histories, last_events, rng, n_samples=N_SAMPLES, horizon=HORIZON):
    cumulative = np.cumsum(transition_table(histories), axis=1)
    event, out = np.repeat(last_events, n_samples), []
    for _ in range(horizon):
        u = rng.random(len(event))[:, None]
        event = np.minimum((u > cumulative[event]).sum(axis=1), N_CLASSES - 1)
        out.append(event)
    return np.stack(out, axis=1).reshape(len(last_events), n_samples, horizon)


def generate_unigram(histories, n, rng):
    share = np.bincount(np.concatenate([h.events for h in histories]))
    return rng.choice(N_CLASSES, size=(n, N_SAMPLES, HORIZON), p=share / share.sum())


# ------------------------------------------------------------------ comparison with real sequences

def compare_halves(distance, generated, real):
    """Average distance between generated sequences of half A and real sequences of half B, over 20 splits."""
    rng, half, results = np.random.default_rng(SEED), len(real) // 2, []
    for i in range(20):
        order = rng.permutation(len(real))
        A, B = order[:half], order[half:2 * half]
        results.append(distance(generated[A, i % generated.shape[1]], real[B]))
    return np.mean(results)


def ks(a, b):
    return ks_2samp(a.ravel(), b.ravel()).statistic


LAGS = np.arange(5, 26)
DISTANCES = {
    "js_events": js_divergence,
    "js_bigrams": lambda a, b: js_divergence(ngrams(a, 2), ngrams(b, 2)),
    "js_trigrams": lambda a, b: js_divergence(ngrams(a, 3), ngrams(b, 3)),
    "js_bursts": lambda a, b: js_divergence(np.minimum(burst_lengths(a), 10), np.minimum(burst_lengths(b), 10)),
    "recurrence_gap": lambda a, b: np.abs(same_event_again(a, LAGS) - same_event_again(b, LAGS)).mean(),
    "ks_dominant_share": lambda a, b: ks(count_events(a).max(axis=1), count_events(b).max(axis=1)),
}
GAP_DISTANCES = {
    "gap_wasserstein": lambda a, b: wasserstein_distance(a.ravel(), b.ravel()),
    "duration_ks": lambda a, b: ks(a.sum(axis=1), b.sum(axis=1)),
}


def fit_to_own_future(generated, future, rng):
    """Distance between the samples of a history and its own future, and how much larger the distance to
    the future of another history is."""
    def distance(i, j):
        p, q = (np.bincount(x.ravel(), minlength=N_CLASSES) + 0.5 for x in (generated[i], future[j]))
        return jensenshannon(p, q, base=2) ** 2

    order = rng.permutation(len(generated))
    own = np.mean([distance(i, i) for i in order])
    other = np.mean([distance(i, j) for i, j in zip(order, np.roll(order, 1))])
    return own, other - own


def diagnose(name, generated, real, train, gaps=None, real_gaps=None):
    """One row of the table of diagnostics."""
    row = dict(generator=name)
    for key, distance in DISTANCES.items():
        row[key] = compare_halves(distance, generated, real)
    if gaps is not None:
        for key, distance in GAP_DISTANCES.items():
            row[key] = compare_halves(distance, gaps, real_gaps)
    first = generated[:, 0]
    if name == "real":
        row["classifier_auc"] = 0.5      # nothing to tell apart
    else:
        rng = np.random.default_rng(SEED)
        row["classifier_auc"] = classifier_auc(first, real)
        row["js_own_future"], row["prefix_gain"] = fit_to_own_future(generated[:, 1:], real, rng)
        # the same for a perfect generator: one of its own samples plays the role of the future
        row["js_own_future_if_true"], _ = fit_to_own_future(generated[:, 1:], first, rng)
        row["duplicate_rate"] = np.mean([1 - len(np.unique(g, axis=0)) / len(g) for g in generated])
    row["distinct_4grams"] = len(np.unique(ngrams(first, 4))) / ngrams(first, 4).size
    copied = longest_copied_piece(first, train)
    row["longest_training_match"] = copied.mean()
    row["copies_of_training_window"] = (copied == HORIZON).mean()
    return row


def long_run(d, model, scaler, pool):
    """Generate 100 events after the first 90. Does the generator drift away from the real data?"""
    histories = [h for h in d.val.histories if len(h) >= 190]
    prefixes = [h.first(90) for h in histories]
    real = np.stack([h.events[90:190] for h in histories])
    gru, _ = generate(model, scaler, pool, prefixes, 1, SEED, n_samples=4, horizon=100)
    markov = generate_markov(d.train, last_event_of(prefixes), np.random.default_rng(SEED), n_samples=4, horizon=100)
    out = dict(histories=len(histories))
    for name, x in (("gru", gru), ("markov", markov), ("real", real[:, None])):
        out[name] = dict(
            same_event_again=same_event_again(x.reshape(-1, 100), range(1, 71)).round(4).tolist(),
            js_events_76_to_100=round(compare_halves(js_divergence, x[:, :, 75:], real[:, 75:]), 4),
            classifier_auc=round(classifier_auc(x[:, 0], real), 4) if name != "real" else 0.5)
    return out


def last_event_of(prefixes):
    return np.array([p.events[-1] for p in prefixes])


def main():
    d = load_data()
    model, scaler = train_generator(d)
    pool = gaps_by_bin(d.train, scaler)
    prefixes = [h.first(len(h) - HORIZON) for h in d.val.histories]
    real = np.stack([h.events[-HORIZON:] for h in d.val.histories])
    real_gaps = np.stack([np.diff(h.times)[-HORIZON:] for h in d.val.histories])

    rows = []
    for i, temperature in enumerate((0.8, 1.0, 1.2)):
        events, gaps = generate(model, scaler, pool, prefixes, temperature, SEED + i)
        rows.append(diagnose(f"gru T={temperature}", events, real, d.train, gaps, real_gaps))
        if temperature == 1:
            gru = events
    rng = np.random.default_rng(SEED)
    markov = generate_markov(d.train, last_event_of(prefixes), rng)
    rows.append(diagnose("markov", markov, real, d.train))
    rows.append(diagnose("unigram", generate_unigram(d.train, len(prefixes), rng), real, d.train))
    rows.append(diagnose("real", real[:, None], real, d.train, real_gaps[:, None], real_gaps))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "generation_diagnostics.csv", index=False, float_format="%.4f")
    print(table.set_index("generator").T.round(4).to_string())

    # for Figure 4: maintenance schedule, long sequences and examples
    schedule = {}
    for name, x in (("real", real[:, None]), ("gru", gru), ("markov", markov)):
        sequences = [np.r_[p.events, sample] for p, samples in zip(prefixes, x) for sample in samples]
        first = np.repeat([len(p) for p in prefixes], x.shape[1])
        schedule[name] = chance_after(sequences, EVENTS.index("MAINTENANCE_CHECK"), 28, first).round(4).tolist()
    structure = dict(long=long_run(d, model, scaler, pool), schedule=schedule)
    (RESULTS_DIR / "generation_structure.json").write_text(json.dumps(structure))
    np.savez_compressed(OUTPUT_DIR / "generated.npz", real=real, gru=gru)


if __name__ == "__main__":
    main()
