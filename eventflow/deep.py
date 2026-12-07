"""Part B - deep sequence models (GRU, LSTM, causal Transformer) and their training loop.

How the models read a history
-----------------------------
Each event t becomes one input vector made of
  * a learned embedding of the event type
  * "sensors" : the 16 measurements (standardised, missing -> 0) and 16 "is missing" flags
  * "gaps"    : log of the time since the previous event
  * the position in the history
Two more groups were tried and are off in the final models:
  * "context" : learned embeddings of severity, shift, operator group, device family, firmware
  * "recency" : steps and time since each event type last happened
The network reads events left to right and, at every position t, outputs a probability
distribution over the event at t+1. It can never look at later events.

Training uses every position of every history as a target (teacher forcing). For validation we read
the output at every scored cut, for a test prefix we read the output at its last event.

Experiments are started through  python -m eventflow.run_deep ...
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import CAT_COLS, SEED, log_loss
from .data import N_CLASSES
from .features import steps_and_time_since

N_GAP_BINS = 16        # only used by the sequence generator
MIN_TARGET = 10        # events before this position are not used as training targets
MAX_LEN = 256
INPUT_SLICES = {"sensors": slice(0, 32), "gaps": slice(32, 33), "recency": slice(33, 33 + 2 * N_CLASSES),
                "position": slice(33 + 2 * N_CLASSES, 34 + 2 * N_CLASSES)}
N_NUMERIC = 34 + 2 * N_CLASSES


@dataclass(frozen=True)
class DeepConfig:
    arch: str = "gru"              # "gru", "lstm" or "transformer"
    d_model: int = 256
    layers: int = 2
    dropout: float = 0.3
    heads: int = 4                 # Transformer only
    position: str = "relative"     # Transformer only: "relative" or "absolute"
    inputs: tuple = ("sensors", "gaps")   # what the model sees besides the event type
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch: int = 64
    epochs: int = 20
    max_context: int = 0           # 0 = full history; k = the model only ever sees the last k events
    one_target: bool = False       # True = only one random target per history and epoch
    gap_head: bool = False         # also predict the next time gap (used for generation)
    seed: int = SEED


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------------ histories -> tensors

class Scaler:
    """Statistics needed to build the numeric inputs. Fitted on the training histories only."""

    def __init__(self, seqs):
        x = np.concatenate([s.nums for s in seqs])
        self.mu, self.sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0) + 1e-6
        gaps = np.concatenate([np.diff(s.times) for s in seqs])
        self.gap_mu, self.gap_sd = np.log(gaps).mean(), np.log(gaps).std()
        # equal-count bins for the gap head of the generator
        self.gap_edges = np.quantile(gaps, np.linspace(0, 1, N_GAP_BINS + 1))

    def scale_gap(self, gap):
        return (np.log(np.maximum(gap, 1e-3)) - self.gap_mu) / self.gap_sd

    def gap_bin(self, gap):
        return np.clip(np.searchsorted(self.gap_edges, gap, side="right") - 1, 0, N_GAP_BINS - 1)


def numeric_inputs(s, scaler: Scaler) -> np.ndarray:
    """(T, N_NUMERIC) numeric inputs of one history. Row t only uses events 0..t."""
    T = len(s)
    out = np.zeros((T, N_NUMERIC), np.float32)
    z = (s.nums - scaler.mu) / scaler.sd
    out[:, INPUT_SLICES["sensors"]] = np.concatenate([np.clip(np.nan_to_num(z), -6, 6), np.isnan(z)], axis=1)
    gaps = np.diff(s.times, prepend=0.0)             # the clock starts at 0
    out[:, INPUT_SLICES["gaps"]] = scaler.scale_gap(gaps)[:, None]
    since = np.concatenate(steps_and_time_since(s.events, s.times), axis=1)
    out[:, INPUT_SLICES["recency"]] = np.log1p(since) / 3 - 0.8
    out[:, INPUT_SLICES["position"]] = (np.arange(T) / 250.0)[:, None]
    return out


class Batchable:
    """All histories as padded tensors on the device. Padding sits after the real events."""

    def __init__(self, seqs, scaler: Scaler, device):
        n, T = len(seqs), max(len(s) for s in seqs)
        ev = np.full((n, T), N_CLASSES, np.int64)     # N_CLASSES = padding token
        cats = np.zeros((n, T, len(CAT_COLS)), np.int64)
        num = np.zeros((n, T, N_NUMERIC), np.float32)
        gap = np.zeros((n, T), np.int64)
        for i, s in enumerate(seqs):
            L = len(s)
            ev[i, :L], cats[i, :L], num[i, :L] = s.events, s.cats, numeric_inputs(s, scaler)
            gap[i, :L] = scaler.gap_bin(np.diff(s.times, prepend=0.0))
        self.len = torch.tensor([len(s) for s in seqs], device=device)
        self.ev, self.cats, self.num, self.gap = (torch.from_numpy(a).to(device) for a in (ev, cats, num, gap))

    def __len__(self):
        return len(self.len)


# ------------------------------------------------------------------ models

class EventEncoder(nn.Module):
    """Turns (event, context, numbers) at each position into one d_model vector."""

    def __init__(self, cfg: DeepConfig, cat_sizes):
        super().__init__()
        d = cfg.d_model
        self.ev = nn.Embedding(N_CLASSES + 1, d)      # +1 = padding token
        self.cat = nn.ModuleList([nn.Embedding(n, d) for n in cat_sizes]) if "context" in cfg.inputs else None
        used = [i for g in ("sensors", "gaps", "recency", "position") if g in cfg.inputs or g == "position"
                for i in range(*INPUT_SLICES[g].indices(N_NUMERIC))]
        self.register_buffer("used", torch.tensor(used))
        self.num = nn.Sequential(nn.Linear(len(used), d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, ev, cats, num):
        h = self.ev(ev) + self.num(num[..., self.used])
        if self.cat is not None:
            for i, emb in enumerate(self.cat):
                h = h + emb(cats[..., i])
        return self.drop(self.norm(h))


class AttentionBlock(nn.Module):
    """Pre-norm Transformer block: masked self-attention, then a feed-forward layer."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        B, T, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ff(self.norm2(x)))


class CausalTransformer(nn.Module):
    """position="absolute": a learned vector per position is added to the input (standard).
    position="relative": each attention head learns a bias for every distance "j events ago"."""

    def __init__(self, cfg: DeepConfig):
        super().__init__()
        d = cfg.d_model
        if cfg.position == "absolute":
            self.pos = nn.Embedding(MAX_LEN, d)
        self.bias = nn.Parameter(torch.zeros(cfg.heads, MAX_LEN), requires_grad=cfg.position == "relative")
        self.blocks = nn.ModuleList([AttentionBlock(d, cfg.heads, cfg.dropout) for _ in range(cfg.layers)])
        i = torch.arange(MAX_LEN)
        self.register_buffer("distance", (i[:, None] - i[None, :]).clamp(min=0))
        self.register_buffer("future", i[:, None] < i[None, :])
        self.absolute = cfg.position == "absolute"

    def forward(self, h):
        T = h.shape[1]
        if self.absolute:
            h = h + self.pos(torch.arange(T, device=h.device))
        bias = self.bias[:, self.distance[:T, :T]].masked_fill(self.future[:T, :T], float("-inf"))[None]
        for block in self.blocks:
            h = block(h, bias)
        return h


class SeqModel(nn.Module):
    def __init__(self, cfg: DeepConfig, cat_sizes):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.enc = EventEncoder(cfg, cat_sizes)
        if cfg.arch in ("gru", "lstm"):
            rnn = nn.GRU if cfg.arch == "gru" else nn.LSTM
            self.core = rnn(d, d, num_layers=cfg.layers, batch_first=True,
                            dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        else:
            self.core = CausalTransformer(cfg)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CLASSES)
        if cfg.gap_head:
            # bin of the NEXT gap, given the history and the next event
            self.next_ev = nn.Embedding(N_CLASSES + 1, d)
            self.gap = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_GAP_BINS))

    def hidden(self, ev, cats, num, state=None):
        """Hidden vector at every position. `state` continues an RNN from an earlier call."""
        h = self.enc(ev, cats, num)
        if self.cfg.arch == "transformer":
            return self.out_norm(self.core(h)), None
        h, state = self.core(h, state)
        return self.out_norm(h), state

    def forward(self, ev, cats, num):
        return self.head(self.hidden(ev, cats, num)[0])

    def gap_logits(self, h, next_ev):
        return self.gap(torch.cat([h, self.next_ev(next_ev)], dim=-1))


# ------------------------------------------------------------------ training

def full_batch(data: Batchable, rows):
    """Whole histories. Returns inputs, targets (next event), next gap bins and a target mask."""
    T = int(data.len[rows].max())
    ev = data.ev[rows, :T]
    pos = torch.arange(T - 1, device=ev.device)
    use = (pos >= MIN_TARGET) & (pos < data.len[rows, None] - 1)
    return ev[:, :-1], data.cats[rows, :T - 1], data.num[rows, :T - 1], ev[:, 1:], data.gap[rows, 1:T], use


def window_batch(data: Batchable, rows, k, rng):
    """Histories cut into windows of k events, so the model never sees more than k events.

    Windows overlap by half and only the second half of each window is used as targets. Every
    position is still a target exactly once per epoch, as in `full_batch`, so models with short and
    full context get the same amount of supervision.
    """
    step = max(1, k // 2)
    T = int(data.len[rows].max())
    first = -int(rng.integers(step)) - (k - step)
    start = torch.arange(first, T, step, device=data.ev.device)
    idx = start[:, None] + torch.arange(k, device=data.ev.device)            # (windows, k)
    inside, i = (idx >= 0) & (idx < T - 1), idx.clamp(0, T - 2)
    ev = data.ev[rows][:, i].masked_fill(~inside, N_CLASSES)
    use = inside & (idx >= MIN_TARGET) & (torch.arange(k, device=idx.device) >= k - step)
    use = use[None] & (idx[None] < data.len[rows, None, None] - 1)
    flat = lambda a: a.reshape(-1, *a.shape[2:])
    return (flat(ev), flat(data.cats[rows][:, i]), flat(data.num[rows][:, i] * inside[None, :, :, None]),
            flat(data.ev[rows][:, i + 1]), flat(data.gap[rows][:, i + 1]), flat(use))


def keep_one_target(use):
    """Keep one random target per row (ablation: how much does it help to train on all positions?)."""
    pick = torch.where(use, torch.rand(use.shape, device=use.device), -1.0).argmax(dim=1)
    return use & F.one_hot(pick, use.shape[1]).bool()


def train_model(cfg: DeepConfig, train_seqs, cat_sizes, val=None, verbose=True):
    """Train for a fixed number of epochs. Returns (model, scaler, learning curve).

    If `val` is given, its log loss is recorded after every epoch. It is only used to choose
    hyper-parameters between runs; there is no early stopping inside a run.
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = get_device()
    scaler = Scaler(train_seqs)
    data = Batchable(train_seqs, scaler, device)
    val_data = Batchable(val.seqs, scaler, device) if val is not None else None
    model = SeqModel(cfg, cat_sizes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = int(np.ceil(len(data) / cfg.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.1)
    curve = []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(len(data))).to(device)
        total = torch.zeros((), device=device)
        for b in range(steps):
            rows = order[b * cfg.batch:(b + 1) * cfg.batch]
            ev, cats, num, target, gap, use = (window_batch(data, rows, cfg.max_context, rng) if cfg.max_context
                                               else full_batch(data, rows))
            if cfg.one_target:
                use = keep_one_target(use)
            w = use.float() / use.sum()
            h, _ = model.hidden(ev, cats, num)
            # padding targets have weight 0; clamp only keeps their index valid
            ce = F.cross_entropy(model.head(h).flatten(0, 1), target.clamp(max=N_CLASSES - 1).flatten(),
                                 reduction="none")
            loss = event_loss = (ce * w.flatten()).sum()
            if cfg.gap_head:
                gap_ce = F.cross_entropy(model.gap_logits(h, target).flatten(0, 1), gap.flatten(), reduction="none")
                loss = event_loss + (gap_ce * w.flatten()).sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += event_loss.detach()
        row = dict(epoch=ep, train=total.item() / steps)
        if val is not None:
            row["val"] = log_loss(val.y, predict_val(model, val_data, val), val.w)
        curve.append(row)
        if verbose:
            print(f"  epoch {ep:2d}  train {row['train']:.4f}" + (f"  val {row['val']:.4f}" if "val" in row else ""),
                  flush=True)
    return model, scaler, curve


# ------------------------------------------------------------------ prediction

@torch.no_grad()
def predict_all_positions(model, data: Batchable, batch=256) -> np.ndarray:
    """(n, T, 14): at position t, the probabilities for event t+1 given events 0..t."""
    model.eval()
    out = [F.softmax(model(data.ev[i:i + batch], data.cats[i:i + batch], data.num[i:i + batch]).float(), -1).cpu()
           for i in range(0, len(data), batch)]
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_windows(model, data: Batchable, hist, cut, k, batch=4096) -> np.ndarray:
    """Probabilities for event number `cut` of history `hist`, using only the k events before it."""
    model.eval()
    hist, cut = torch.as_tensor(hist, device=data.ev.device), torch.as_tensor(cut, device=data.ev.device)
    out = []
    for i in range(0, len(hist), batch):
        h = hist[i:i + batch, None]
        pos = cut[i:i + batch, None] - k + torch.arange(k, device=h.device)
        out.append(F.softmax(model(data.ev[h, pos], data.cats[h, pos], data.num[h, pos])[:, -1].float(), -1).cpu())
    return torch.cat(out).numpy()


def predict_cuts(model, data: Batchable, hist, cut) -> np.ndarray:
    """Probabilities for event number `cut` of history `hist`, for many (history, cut) pairs."""
    if model.cfg.max_context:
        return predict_windows(model, data, hist, cut, model.cfg.max_context)
    return predict_all_positions(model, data)[np.asarray(hist), np.asarray(cut) - 1]


def predict_val(model, val_data: Batchable, val) -> np.ndarray:
    return predict_cuts(model, val_data, val.idx, val.cut)


def predict_next(model, scaler, prefixes) -> np.ndarray:
    """Probabilities for the event right after each observed prefix (used for the test set)."""
    data = Batchable(prefixes, scaler, get_device())
    return predict_cuts(model, data, np.arange(len(prefixes)), np.array([len(s) for s in prefixes]))
