"""Part B - deep sequence models (GRU and causal Transformer) and their training loop.

How the models read a history
-----------------------------
Each event t becomes one input vector made of
  * a learned embedding of the event type
  * learned embeddings of the categorical context (severity, shift, operator, device, firmware)
  * the 16 measurements (standardised with train-part statistics, missing -> 0) + 16 missing flags
  * the time gap since the previous event (log scale) and the position in the history
The network reads events left to right and, at every position t, outputs a probability
distribution over the event at t+1. During training every position gives a training signal
(teacher forcing); for a validation/test prefix we read the output at the last position.

Run experiments through  python -m eventflow.run_deep ...
"""
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import CAT_COLS, NUM_COLS, SEED, log_loss
from .data import N_CLASSES

N_GAP_BINS = 16


@dataclass
class DeepConfig:
    arch: str = "gru"            # "gru" or "transformer"
    d_model: int = 128
    layers: int = 2
    heads: int = 4
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch: int = 64
    epochs: int = 20
    patience: int = 4
    use_sensors: bool = True
    use_gaps: bool = True
    use_context: bool = True
    max_context: int = 0         # 0 = full history; k = model only ever sees the last k events
    min_target_pos: int = 10     # positions before this are not used in the loss
    gap_head: bool = False       # also predict the next time gap (used for generation)
    seed: int = SEED
    extra: dict = field(default_factory=dict)


class Standardizer:
    def fit(self, seqs):
        x = np.concatenate([s.nums for s in seqs])
        self.mu = np.nanmean(x, 0)
        self.sd = np.nanstd(x, 0) + 1e-6
        g = np.concatenate([np.diff(s.times) for s in seqs])
        lg = np.log(g)
        self.gap_mu, self.gap_sd = lg.mean(), lg.std()
        # quantile bins for the generative gap head
        self.gap_edges = np.quantile(g, np.linspace(0, 1, N_GAP_BINS + 1))
        self.gap_edges[0], self.gap_edges[-1] = 0.0, g.max() + 1e-3
        return self


def gap_bin(gaps, edges):
    return np.clip(np.searchsorted(edges, gaps, side="right") - 1, 0, N_GAP_BINS - 1)


def encode_seq(s, st: Standardizer):
    """numpy arrays for one sequence (inputs for every position)."""
    z = (s.nums - st.mu) / st.sd
    miss = np.isnan(z)
    z = np.clip(np.nan_to_num(z, nan=0.0), -6, 6)
    gaps = np.r_[np.median(np.diff(s.times)) if len(s.times) > 1 else 1.0, np.diff(s.times)]
    lg = (np.log(np.maximum(gaps, 1e-3)) - st.gap_mu) / st.gap_sd
    pos = np.arange(len(s.events)) / 250.0
    num = np.concatenate([z, miss.astype(np.float32), lg[:, None], pos[:, None]], 1).astype(np.float32)
    return s.events.astype(np.int64), s.cats.astype(np.int64), num, gaps


N_NUM_IN = 2 * len(NUM_COLS) + 2


class EventEncoder(nn.Module):
    """Turns (event, context, numbers) at each position into one d_model vector."""

    def __init__(self, cfg: DeepConfig, cat_sizes):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.ev = nn.Embedding(N_CLASSES + 1, d)  # +1 = padding/start token
        self.cat = nn.ModuleList([nn.Embedding(n, d) for n in cat_sizes])
        self.num = nn.Sequential(nn.Linear(N_NUM_IN, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.ones(N_NUM_IN)
        if not cfg.use_sensors:
            mask[: 2 * len(NUM_COLS)] = 0
        if not cfg.use_gaps:
            mask[2 * len(NUM_COLS)] = 0
        self.register_buffer("num_mask", mask)

    def forward(self, ev, cats, num):
        h = self.ev(ev)
        if self.cfg.use_context:
            for i, emb in enumerate(self.cat):
                h = h + emb(cats[..., i])
        h = h + self.num(num * self.num_mask)
        return self.drop(self.norm(h))


class SeqModel(nn.Module):
    def __init__(self, cfg: DeepConfig, cat_sizes):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.enc = EventEncoder(cfg, cat_sizes)
        if cfg.arch == "gru":
            self.core = nn.GRU(d, d, num_layers=cfg.layers, batch_first=True,
                               dropout=cfg.dropout if cfg.layers > 1 else 0)
        elif cfg.arch == "transformer":
            self.pos = nn.Embedding(512, d)
            layer = nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, cfg.dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.core = nn.TransformerEncoder(layer, cfg.layers)
        else:
            raise ValueError(cfg.arch)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CLASSES)
        if cfg.gap_head:
            # predicts the bin of the NEXT gap, conditioned on history and the next event
            self.gap = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_GAP_BINS))
            self.next_ev = nn.Embedding(N_CLASSES, d)

    def hidden(self, ev, cats, num, pad_mask=None):
        h = self.enc(ev, cats, num)
        if self.cfg.arch == "gru":
            h, _ = self.core(h)
        else:
            T = h.shape[1]
            h = h + self.pos(torch.arange(T, device=h.device))[None]
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=h.device), 1)
            h = self.core(h, mask=causal, src_key_padding_mask=pad_mask, is_causal=True)
        return self.out_norm(h)

    def forward(self, ev, cats, num, pad_mask=None):
        return self.head(self.hidden(ev, cats, num, pad_mask))

    def gap_logits(self, h, next_ev):
        return self.gap(torch.cat([h, self.next_ev(next_ev)], -1))


# ---------------------------------------------------------------- batching

def make_batch(items, device):
    """items: list of (ev, cats, num, target, gapbin, weight) numpy arrays of varying length.
    Right-padded; for the Transformer padded keys are masked out, for the GRU padding
    sits after the real events so it never influences real positions."""
    T = max(len(it[0]) for it in items)
    B = len(items)
    ev = np.full((B, T), N_CLASSES, np.int64)
    cats = np.zeros((B, T, len(CAT_COLS)), np.int64)
    num = np.zeros((B, T, N_NUM_IN), np.float32)
    tgt = np.zeros((B, T), np.int64)
    gb = np.zeros((B, T), np.int64)
    w = np.zeros((B, T), np.float32)
    pad = np.ones((B, T), bool)
    for i, (e, c, n, t, g, ww) in enumerate(items):
        L = len(e)
        ev[i, :L], cats[i, :L], num[i, :L], tgt[i, :L], gb[i, :L], w[i, :L] = e, c, n, t, g, ww
        pad[i, :L] = False
    tt = lambda a: torch.from_numpy(a).to(device)
    return tt(ev), tt(cats), tt(num), tt(tgt), tt(gb), tt(w), tt(pad)


def training_items(enc_seqs, cfg: DeepConfig, st, rng):
    """One item per sequence per epoch. With max_context=k a random window of k+1 events is cut."""
    items = []
    for ev, cats, num, gaps in enc_seqs:
        T = len(ev)
        tgt = np.r_[ev[1:], 0]
        gb = np.r_[gap_bin(gaps[1:], st.gap_edges), 0]
        w = np.zeros(T, np.float32)
        w[cfg.min_target_pos:T - 1] = 1
        if cfg.max_context:
            k = cfg.max_context
            start = rng.integers(0, T - k)  # window [start, start+k)
            sl = slice(start, start + k)
            w2 = np.zeros(k, np.float32)
            w2[-1] = 1  # only the last position has exactly k events of context
            items.append((ev[sl], cats[sl], num[sl], tgt[sl], gb[sl], w2))
        else:
            items.append((ev, cats, num, tgt, gb, w))
    return items


def prefix_items(enc_prefixes, cfg: DeepConfig):
    items = []
    for ev, cats, num, gaps in enc_prefixes:
        if cfg.max_context:
            ev, cats, num = ev[-cfg.max_context:], cats[-cfg.max_context:], num[-cfg.max_context:]
        L = len(ev)
        items.append((ev, cats, num, np.zeros(L, np.int64), np.zeros(L, np.int64), np.zeros(L, np.float32)))
    return items


@torch.no_grad()
def predict_prefixes(model, items, device, batch=128):
    model.eval()
    out = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        ev, cats, num, _, _, _, pad = make_batch(chunk, device)
        logits = model(ev, cats, num, pad)
        last = torch.tensor([len(it[0]) - 1 for it in chunk], device=device)
        out.append(F.softmax(logits[torch.arange(len(chunk), device=device), last], -1).cpu().numpy())
    return np.concatenate(out)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_model(cfg: DeepConfig, tr, va, va_y, cat_sizes, verbose=True):
    """Train with early stopping on validation log loss. Returns (model, best_val_loss, history, st)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = get_device()
    st = Standardizer().fit(tr)
    enc_tr = [encode_seq(s, st) for s in tr]
    va_items = prefix_items([encode_seq(s, st) for s in va], cfg)
    model = SeqModel(cfg, cat_sizes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = int(np.ceil(len(enc_tr) / cfg.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch,
                                                pct_start=0.1)
    best, best_state, history, bad = np.inf, None, [], 0
    for ep in range(cfg.epochs):
        model.train()
        items = training_items(enc_tr, cfg, st, rng)
        order = rng.permutation(len(items))
        tot, n = 0.0, 0.0
        for b in range(steps_per_epoch):
            chunk = [items[i] for i in order[b * cfg.batch:(b + 1) * cfg.batch]]
            ev, cats, num, tgt, gb, w, pad = make_batch(chunk, device)
            h = model.hidden(ev, cats, num, pad)
            logits = model.head(h)
            loss_pos = F.cross_entropy(logits.reshape(-1, N_CLASSES), tgt.reshape(-1), reduction="none")
            loss = (loss_pos * w.reshape(-1)).sum() / w.sum()
            if cfg.gap_head:
                gl = model.gap_logits(h, tgt)
                gloss = F.cross_entropy(gl.reshape(-1, N_GAP_BINS), gb.reshape(-1), reduction="none")
                loss = loss + (gloss * w.reshape(-1)).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * w.sum().item()
            n += w.sum().item()
        p = predict_prefixes(model, va_items, device)
        vl = log_loss(va_y, p)
        history.append((ep + 1, tot / n, vl))
        if verbose:
            print(f"  epoch {ep + 1:2d} train {tot / n:.4f} val {vl:.4f}", flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, best, history, st
