"""Part C - generative event-sequence analysis.

Generator
---------
A reduced GRU that only sees event types and time gaps (sensors are not available for
future steps). It has two heads: P(next event | history) and P(next gap bin | history,
next event). Trained on the train-part only.

Procedure
---------
* Held-out prefixes: N_PREFIX validation sequences (never used to train the generator).
  For each, cut at a random point c with at least HORIZON real events after it.
* From each prefix draw N_SAMPLES continuations of HORIZON steps by ancestral sampling:
  sample event ~ softmax(logits / temperature), sample gap bin given that event, draw the
  gap uniformly inside the bin, append both, repeat. (No greedy decoding.)
* Compare generated continuations with the REAL continuations of the same prefixes,
  and with two simple reference generators:
    unigram : draws events independently from training frequencies (right counts, no order)
    bigram  : first-order Markov chain from the training transition table

Diagnostics (all written to results/generation_diagnostics.csv)
  marginal    : JS divergence of event frequencies
  sequential  : JS divergence of bigram and trigram frequencies; run-length (burst) JS
  long-range  : per-prefix conditioning gain = how much closer each continuation is to ITS
                OWN real future than to a random other prefix's future; JS drift by horizon
  diversity   : distinct-n ratios, duplicate rate among samples of the same prefix
  memorisation: share of generated 10-grams that exist in training data (vs. real
                held-out continuations as reference), exact copies of 30-step training windows
  temporal    : Wasserstein distance and KS statistic of inter-arrival gaps

Run:  python -m eventflow.generation
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from .common import ARTIFACT_DIR, FIG_DIR, RESULTS_DIR, SEED, log_experiment, log_loss, set_seed, accuracy
from .data import EVENTS, N_CLASSES, load_all
from .deep import (N_GAP_BINS, DeepConfig, encode_seq, get_device, predict_prefixes, prefix_items,
                   train_model)

N_PREFIX = 200
N_SAMPLES = 10
HORIZON = 30
TEMPERATURES = (0.8, 1.0, 1.2)
MAIN_T = 1.0


# ------------------------------------------------------------------ generator

def train_generator(d):
    cfg = DeepConfig(arch="gru", d_model=128, layers=2, dropout=0.2, use_sensors=False,
                     use_context=False, use_gaps=True, gap_head=True, epochs=20)
    path = ARTIFACT_DIR / "generator.pt"
    model, best, hist, st = train_model(cfg, d["tr"], d["va"], d["va_y"], d["enc"].cat_sizes)
    p = predict_prefixes(model, prefix_items([encode_seq(s, st) for s in d["va"]], cfg), get_device())
    log_experiment("C", "gru-generator", "events+gaps only, gap head", "val", log_loss(d["va_y"], p),
                   accuracy(d["va_y"], p), f"epochs={len(hist)}")
    torch.save(model.state_dict(), path)
    return model, st, cfg


@torch.no_grad()
def rollout(model, st, prefixes, n_samples, horizon, temperature, rng):
    """prefixes: list of Seq. Returns events (P, S, H) and gaps (P, S, H)."""
    device = get_device()
    model.eval()
    P = len(prefixes)
    ev_out = np.zeros((P, n_samples, horizon), np.int64)
    gap_out = np.zeros((P, n_samples, horizon))
    gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 31)))
    for i0 in range(0, P, 20):
        chunk = prefixes[i0:i0 + 20]
        # replicate each prefix n_samples times; all prefixes in a chunk are left-aligned and
        # the GRU is run on the full (growing) history at each step - simple and exact.
        seqs = []
        for s in chunk:
            ev, cats, num, gaps = encode_seq(s, st)
            for _ in range(n_samples):
                seqs.append([list(ev), cats, [row for row in num], list(s.times)])
        for h in range(horizon):
            T = max(len(x[0]) for x in seqs)
            B = len(seqs)
            evb = np.full((B, T), N_CLASSES, np.int64)
            numb = np.zeros((B, T, num.shape[1]), np.float32)
            catb = np.zeros((B, T, cats.shape[1]), np.int64)
            last = np.zeros(B, np.int64)
            for b, (e, c, n, t) in enumerate(seqs):
                L = len(e)
                evb[b, :L] = e
                numb[b, :L] = np.stack(n)
                last[b] = L - 1
            tt = lambda a: torch.from_numpy(a).to(device)
            hid = model.hidden(tt(evb), tt(catb), tt(numb))
            hl = hid[torch.arange(B, device=device), tt(last)]
            probs = F.softmax(model.head(hl) / temperature, -1).cpu()
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            gprobs = F.softmax(model.gap_logits(hl, nxt.to(device)), -1).cpu()
            gb = torch.multinomial(gprobs, 1, generator=gen).squeeze(1).numpy()
            lo, hi = st.gap_edges[gb], st.gap_edges[gb + 1]
            g = lo + (hi - lo) * rng.random(B)
            for b in range(B):
                e, c, n, t = seqs[b]
                t.append(t[-1] + g[b])
                e.append(int(nxt[b]))
                row = np.zeros(num.shape[1], np.float32)
                row[-2] = (np.log(max(g[b], 1e-3)) - st.gap_mu) / st.gap_sd
                row[-1] = len(e) / 250.0 - 1 / 250.0
                n.append(row)
                pi, si = divmod(b, n_samples)
                ev_out[i0 + pi, si, h] = nxt[b]
                gap_out[i0 + pi, si, h] = g[b]
    return ev_out, gap_out


def reference_generators(tr, P, S, H, rng):
    allev = np.concatenate([s.events for s in tr])
    freq = np.bincount(allev, minlength=N_CLASSES) / len(allev)
    uni = rng.choice(N_CLASSES, size=(P, S, H), p=freq)
    M = np.ones((N_CLASSES, N_CLASSES))
    for s in tr:
        np.add.at(M, (s.events[:-1], s.events[1:]), 1)
    M /= M.sum(1, keepdims=True)
    return uni, M


def markov_rollout(M, last_events, S, H, rng):
    out = np.zeros((len(last_events), S, H), np.int64)
    for p, e0 in enumerate(last_events):
        for s in range(S):
            e = e0
            for h in range(H):
                e = rng.choice(N_CLASSES, p=M[e])
                out[p, s, h] = e
    return out


# ------------------------------------------------------------------ diagnostics

def ngram_counts(seqs, n):
    c = Counter()
    for s in seqs:
        s = tuple(s)
        c.update(s[i:i + n] for i in range(len(s) - n + 1))
    return c


def js_counts(a: Counter, b: Counter):
    keys = sorted(set(a) | set(b))
    pa = np.array([a.get(k, 0) for k in keys], float)
    pb = np.array([b.get(k, 0) for k in keys], float)
    return float(jensenshannon(pa / pa.sum(), pb / pb.sum(), base=2) ** 2)


def run_lengths(seqs):
    out = []
    for s in seqs:
        r = 1
        for i in range(1, len(s)):
            if s[i] == s[i - 1]:
                r += 1
            else:
                out.append(r)
                r = 1
        out.append(r)
    return Counter(min(x, 8) for x in out)


def distinct_n(seqs, n):
    c = ngram_counts(seqs, n)
    return len(c) / max(sum(c.values()), 1)


def conditioning_gain(gen, real, rng):
    """Mean JS(own real future, generated) for random other prefix minus for own prefix.
    > 0 means the generator's continuation depends on the specific prefix."""
    P = len(real)
    def js_hist(a, b):
        ha = np.bincount(a, minlength=N_CLASSES) + 0.5
        hb = np.bincount(b, minlength=N_CLASSES) + 0.5
        return jensenshannon(ha / ha.sum(), hb / hb.sum(), base=2) ** 2
    own = np.mean([js_hist(gen[p].ravel(), real[p]) for p in range(P)])
    perm = rng.permutation(P)
    perm = np.where(perm == np.arange(P), (perm + 1) % P, perm)
    other = np.mean([js_hist(gen[p].ravel(), real[perm[p]]) for p in range(P)])
    return float(other - own), float(own)


def diagnostics(name, gen, real, train_10grams, train_30windows, rng, gen_gaps=None, real_gaps=None):
    """gen: (P, S, H) ints; real: (P, H) ints."""
    P, S, H = gen.shape
    flat_gen = [list(gen[p, s]) for p in range(P) for s in range(S)]
    flat_real = [list(r) for r in real]
    row = dict(generator=name)
    row["JS_unigram"] = js_counts(ngram_counts(flat_gen, 1), ngram_counts(flat_real, 1))
    row["JS_bigram"] = js_counts(ngram_counts(flat_gen, 2), ngram_counts(flat_real, 2))
    row["JS_trigram"] = js_counts(ngram_counts(flat_gen, 3), ngram_counts(flat_real, 3))
    row["JS_runlength"] = js_counts(run_lengths(flat_gen), run_lengths(flat_real))
    row["cond_gain"], row["JS_own_prefix"] = conditioning_gain(gen, real, rng)
    for a, b in [(0, 10), (10, 20), (20, 30)]:
        row[f"JS_unigram_steps{a + 1}-{b}"] = js_counts(
            ngram_counts([x[a:b] for x in flat_gen], 1), ngram_counts([x[a:b] for x in flat_real], 1))
    # diversity: compare equal-sized sets (P sequences: one sample per prefix vs real)
    one = [list(gen[p, 0]) for p in range(P)]
    for n in (2, 3, 4):
        row[f"distinct{n}"] = distinct_n(one, n)
    dup = [1 - len({tuple(gen[p, s]) for s in range(S)}) / S for p in range(P)]
    row["dup_rate_within_prefix"] = float(np.mean(dup))
    g10 = ngram_counts(flat_gen, 10)
    row["share_10grams_seen_in_train"] = sum(v for k, v in g10.items() if k in train_10grams) / sum(g10.values())
    row["exact_copy_of_train_window"] = float(np.mean([tuple(x) in train_30windows for x in flat_gen]))
    if gen_gaps is not None:
        gg = gen_gaps.ravel()
        rg = np.concatenate(real_gaps)
        row["gap_wasserstein"] = float(wasserstein_distance(gg, rg))
        row["gap_KS"] = float(ks_2samp(gg, rg).statistic)
        row["gap_mean"] = float(gg.mean())
    return row


def real_reference_row(real, real_gaps, train_10grams, train_30windows, split_rng):
    """Diagnostics of real continuations against OTHER real continuations (noise floor)."""
    P = len(real)
    idx = split_rng.permutation(P)
    a, b = idx[: P // 2], idx[P // 2:]
    flat_a, flat_b = [list(real[i]) for i in a], [list(real[i]) for i in b]
    row = dict(generator="real (half vs half)")
    row["JS_unigram"] = js_counts(ngram_counts(flat_a, 1), ngram_counts(flat_b, 1))
    row["JS_bigram"] = js_counts(ngram_counts(flat_a, 2), ngram_counts(flat_b, 2))
    row["JS_trigram"] = js_counts(ngram_counts(flat_a, 3), ngram_counts(flat_b, 3))
    row["JS_runlength"] = js_counts(run_lengths(flat_a), run_lengths(flat_b))
    for n in (2, 3, 4):
        row[f"distinct{n}"] = distinct_n([list(r) for r in real], n)
    g10 = ngram_counts([list(r) for r in real], 10)
    row["share_10grams_seen_in_train"] = sum(v for k, v in g10.items() if k in train_10grams) / sum(g10.values())
    row["exact_copy_of_train_window"] = float(np.mean([tuple(x) in train_30windows for x in real]))
    rg_a = np.concatenate([real_gaps[i] for i in a]); rg_b = np.concatenate([real_gaps[i] for i in b])
    row["gap_wasserstein"] = float(wasserstein_distance(rg_a, rg_b))
    row["gap_KS"] = float(ks_2samp(rg_a, rg_b).statistic)
    row["gap_mean"] = float(np.concatenate(real_gaps).mean())
    return row


# ------------------------------------------------------------------ main

def main():
    set_seed()
    rng = np.random.default_rng(SEED)
    d = load_all()
    model, st, cfg = train_generator(d)

    # held-out prefixes with HORIZON real events after the cut
    cand = [s for s in d["va_full"] if len(s.events) >= 90 + HORIZON]
    pick = rng.choice(len(cand), size=N_PREFIX, replace=False)
    prefixes, real, real_gaps = [], [], []
    from .data import Seq
    for i in pick:
        s = cand[i]
        c = int(rng.integers(90, len(s.events) - HORIZON + 1))
        prefixes.append(Seq(s.sid, s.events[:c], s.times[:c], s.cats[:c], s.nums[:c]))
        real.append(s.events[c:c + HORIZON])
        real_gaps.append(np.diff(s.times[c - 1:c + HORIZON]))
    real = np.stack(real)

    train_10 = set(ngram_counts([s.events for s in d["tr"]], 10))
    train_30 = set(ngram_counts([s.events for s in d["tr"]], 30))

    rows, samples = [], {}
    for T in TEMPERATURES:
        ev, gp = rollout(model, st, prefixes, N_SAMPLES, HORIZON, T, rng)
        samples[T] = (ev, gp)
        rows.append(diagnostics(f"GRU T={T}", ev, real, train_10, train_30, rng, gp, real_gaps))
        print(rows[-1], flush=True)
    uni, M = reference_generators(d["tr"], N_PREFIX, N_SAMPLES, HORIZON, rng)
    rows.append(diagnostics("unigram (no order)", uni, real, train_10, train_30, rng))
    mk = markov_rollout(M, [p.events[-1] for p in prefixes], N_SAMPLES, HORIZON, rng)
    rows.append(diagnostics("bigram Markov", mk, real, train_10, train_30, rng))
    rows.append(real_reference_row(real, real_gaps, train_10, train_30, rng))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "generation_diagnostics.csv", index=False, float_format="%.4f")
    print(df.T.to_string())

    # representative examples
    ev, gp = samples[MAIN_T]
    lines = [f"Generator: GRU (events + gaps), temperature {MAIN_T}, {N_SAMPLES} samples x {HORIZON} steps "
             f"from each of {N_PREFIX} held-out prefixes.\nShowing the first 12 steps.\n"]
    short = lambda seq: " ".join(EVENTS[e][:10] for e in seq)
    for p in range(4):
        lines.append(f"=== prefix {prefixes[p].sid} (length {len(prefixes[p].events)}) ends with: "
                     f"{short(prefixes[p].events[-5:])}")
        lines.append(f"  REAL : {short(real[p][:12])}")
        for s in range(3):
            lines.append(f"  GEN{s + 1} : {short(ev[p, s, :12])}")
        lines.append("")
    (RESULTS_DIR / "generation_examples.txt").write_text("\n".join(lines))
    print("\n".join(lines))

    make_figure(ev, gp, real, real_gaps, uni, mk, df)


def make_figure(ev, gp, real, real_gaps, uni, mk, df):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    fr = np.bincount(real.ravel(), minlength=N_CLASSES) / real.size
    fg = np.bincount(ev.ravel(), minlength=N_CLASSES) / ev.size
    x = np.arange(N_CLASSES)
    ax[0].bar(x - 0.2, fr, 0.4, label="real"); ax[0].bar(x + 0.2, fg, 0.4, label="GRU T=1")
    ax[0].set_xticks(x); ax[0].set_xticklabels([e[:9] for e in EVENTS], rotation=90, fontsize=7)
    ax[0].set_title("Marginal event frequencies"); ax[0].legend()
    flat = lambda a: [list(r) for r in a.reshape(-1, a.shape[-1])]
    for name, arr in [("real", real), ("GRU T=1", ev), ("unigram", uni), ("bigram Markov", mk)]:
        rl = run_lengths(flat(arr)); tot = sum(rl.values())
        ax[1].plot(range(1, 9), [rl.get(k, 0) / tot for k in range(1, 9)], marker="o", label=name)
    ax[1].set_yscale("log"); ax[1].set_xlabel("run length of the same event (8 = 8+)")
    ax[1].set_title("Burst (run-length) distribution"); ax[1].legend()
    bins = np.linspace(0, 6, 40)
    ax[2].hist(np.concatenate(real_gaps), bins, density=True, alpha=0.6, label="real")
    ax[2].hist(gp.ravel(), bins, density=True, alpha=0.6, label="GRU T=1")
    ax[2].set_title("Inter-arrival time"); ax[2].legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "generation_comparison.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
