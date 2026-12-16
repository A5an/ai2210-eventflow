"""The neural networks (GRU, LSTM, Transformer) and how they are trained.

Every event becomes one vector: an embedding of the event type plus a small network on the numbers
(sensors, time gap, position). The model reads these vectors from left to right and at every position
gives the probabilities of the next event. It never sees later events.

Training uses every position of every history as an example.
The experiments with these models are in run_deep.py.
"""
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import SEED, loss_per_row
from .data import N_CLASSES
from .features import time_since

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
PADDING = N_CLASSES       # event number used after the end of a short history
MAX_LEN = 256             # longest history is 250
FIRST_TARGET = 10         # the first events are not used as training targets
N_GAP_BINS = 16           # only for the sequence generator (generation.py)


@dataclass(frozen=True)
class Config:
    arch: str                             # "gru", "lstm" or "transformer"
    d_model: int
    layers: int
    dropout: float
    lr: float
    batch: int
    epochs: int
    inputs: tuple = ("sensors", "gaps")   # can also contain "context" and "recency"
    position: str = "relative"            # Transformer only: "relative" or "absolute"
    max_context: int = 0                  # k = the model sees only the last k events, 0 = all
    one_target: bool = False              # True = one random training target per history
    seed: int = SEED


# ------------------------------------------------------------------ histories -> tensors

class Scaler:
    """Averages and spreads of the numbers, from the training histories only."""

    def __init__(self, histories):
        nums = np.concatenate([h.nums for h in histories])
        gaps = np.concatenate([np.diff(h.times) for h in histories])
        self.mean, self.std = np.nanmean(nums, axis=0), np.nanstd(nums, axis=0) + 1e-6
        self.gap_mean, self.gap_std = np.log(gaps).mean(), np.log(gaps).std()
        self.gap_edges = np.quantile(gaps, np.linspace(0, 1, N_GAP_BINS + 1))

    def scale_gap(self, gap):
        return (np.log(np.maximum(gap, 1e-3)) - self.gap_mean) / self.gap_std

    def gap_bin(self, gap):
        return np.clip(np.searchsorted(self.gap_edges, gap, side="right") - 1, 0, N_GAP_BINS - 1)


N_COLUMNS = {"sensors": 32, "gaps": 1, "recency": 2 * N_CLASSES, "context": 0}    # context has its own embeddings


def number_inputs(h, scaler, inputs):
    """The numeric inputs of one history, one row per event."""
    columns = []
    if "sensors" in inputs:
        z = (h.nums - scaler.mean) / scaler.std
        columns += [np.clip(np.nan_to_num(z), -6, 6), np.isnan(z)]       # missing -> 0 and a flag
    if "gaps" in inputs:
        columns += [scaler.scale_gap(np.diff(h.times, prepend=0))]
    if "recency" in inputs:
        columns += [np.log1p(time_since(h.events, h.times)) / 3 - 0.8]
    columns += [np.arange(len(h)) / 250]                                 # position
    return np.column_stack(columns)


@dataclass
class Batch:
    events: torch.Tensor    # (histories, positions)
    cats: torch.Tensor
    nums: torch.Tensor
    target: torch.Tensor    # the next event at every position
    gap: torch.Tensor       # the bin of the next time gap (only for the generator)
    use: torch.Tensor       # True where the target counts


class Tensors:
    """All histories as tensors of the same length, with padding at the end."""

    def __init__(self, histories, scaler, inputs, device=DEVICE):
        def pad(arrays, value=0):
            arrays = [torch.from_numpy(a) for a in arrays]
            return nn.utils.rnn.pad_sequence(arrays, batch_first=True, padding_value=value).to(device)
        self.length = torch.tensor([len(h) for h in histories], device=device)
        self.events = pad([h.events for h in histories], PADDING)
        self.cats = pad([h.cats for h in histories])
        self.nums = pad([number_inputs(h, scaler, inputs).astype(np.float32) for h in histories])
        self.gap = pad([scaler.gap_bin(np.diff(h.times, prepend=0)) for h in histories])

    def batch(self, rows):
        """Inputs are all events but the last, targets are the same events one step later."""
        T = int(self.length[rows].max())
        position = torch.arange(T - 1, device=rows.device)
        return Batch(self.events[rows, :T - 1], self.cats[rows, :T - 1], self.nums[rows, :T - 1],
                     target=self.events[rows, 1:T].clamp(max=N_CLASSES - 1), gap=self.gap[rows, 1:T],
                     use=(position >= FIRST_TARGET) & (position < self.length[rows, None] - 1))


# ------------------------------------------------------------------ models

class AttentionBlock(nn.Module):
    """One Transformer layer: attention, then a small feed-forward network."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        B, T, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ff(self.norm2(x)))


class Transformer(nn.Module):
    """position="relative": every attention head learns one number for each distance "j events ago".
    position="absolute": the standard way, a learned vector for each position is added to the input."""

    def __init__(self, cfg, heads=4):
        super().__init__()
        self.relative = cfg.position == "relative"
        if not self.relative:
            self.position = nn.Embedding(MAX_LEN, cfg.d_model)
        self.bias = nn.Parameter(torch.zeros(heads, MAX_LEN), requires_grad=self.relative)
        self.blocks = nn.ModuleList([AttentionBlock(cfg.d_model, heads, cfg.dropout) for _ in range(cfg.layers)])

    def forward(self, x, state=None):
        position = torch.arange(x.shape[1], device=x.device)
        if not self.relative:
            x = x + self.position(position)
        distance = position[:, None] - position                       # how many events ago, negative = future
        mask = self.bias[:, distance.clamp(min=0)].masked_fill(distance < 0, -torch.inf)
        for block in self.blocks:
            x = block(x, mask[None])
        return x, None


class EventModel(nn.Module):
    def __init__(self, cfg, cat_sizes):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.event_embedding = nn.Embedding(N_CLASSES + 1, d)          # + 1 for the padding
        self.cat_embeddings = nn.ModuleList([nn.Embedding(n, d) for n in cat_sizes] if "context" in cfg.inputs else [])
        n_numbers = sum(N_COLUMNS[i] for i in cfg.inputs) + 1          # + 1 for the position
        self.number_net = nn.Sequential(nn.Linear(n_numbers, d), nn.GELU(), nn.Linear(d, d))
        self.norm_in, self.drop = nn.LayerNorm(d), nn.Dropout(cfg.dropout)
        if cfg.arch == "transformer":
            self.core = Transformer(cfg)
        else:
            rnn = nn.GRU if cfg.arch == "gru" else nn.LSTM
            self.core = rnn(d, d, cfg.layers, batch_first=True, dropout=cfg.dropout if cfg.layers > 1 else 0)
        self.norm_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CLASSES)

    def hidden(self, events, cats, nums, state=None):
        """A summary vector of the history at every position. `state` is the memory of a GRU."""
        x = self.event_embedding(events) + self.number_net(nums)
        for i, embedding in enumerate(self.cat_embeddings):
            x = x + embedding(cats[..., i])
        x, state = self.core(self.drop(self.norm_in(x)), state)
        return self.norm_out(x), state

    def forward(self, events, cats, nums):
        return self.head(self.hidden(events, cats, nums)[0])

    def loss(self, batch):
        return cross_entropy(self(batch.events, batch.cats, batch.nums), batch.target, batch.use)


def cross_entropy(logits, target, use):
    """Average log loss over the positions where use is True."""
    losses = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
    return (losses * (use / use.sum()).flatten()).sum()


# ------------------------------------------------------------------ training and prediction

def train_model(cfg, histories, cat_sizes, val=None, model_class=EventModel):
    """Returns (model, scaler, learning curve). The number of epochs is fixed, there is no early stopping."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    scaler = Scaler(histories)
    data = Tensors(histories, scaler, cfg.inputs)
    val_data = Tensors(val.histories, scaler, cfg.inputs) if val else None
    model = model_class(cfg, cat_sizes).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    steps = int(np.ceil(len(histories) / cfg.batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.1)
    curve = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0
        order = torch.from_numpy(rng.permutation(len(histories))).to(DEVICE)
        for rows in order.split(cfg.batch):
            batch = data.batch(rows)
            if cfg.max_context:
                batch = cut_into_windows(batch, cfg.max_context, rng)
            if cfg.one_target:
                batch = keep_one_target(batch)
            loss = model.loss(batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            schedule.step()
            total += loss.detach()
        row = dict(epoch=epoch, train=total.item() / steps)
        if val:
            losses = loss_per_row(val.y, predict(model, val_data, val))
            row["val"] = np.average(losses, weights=val.weight)
        curve.append(row)
        print("  " + "  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
    return model, scaler, curve


@torch.no_grad()
def predict(model, data, target):
    """Probabilities of event number `cut` of every (history, cut) pair, given only earlier events."""
    model.eval()
    history, cut = torch.from_numpy(target.history), torch.from_numpy(target.cut)
    k = model.cfg.max_context
    out = []
    if k == 0:        # read every history once and take the output at its last observed event
        for i in range(0, len(data.events), 256):
            rows = slice(i, i + 256)
            out.append(model(data.events[rows], data.cats[rows], data.nums[rows]).softmax(-1).cpu())
        return torch.cat(out)[history, cut - 1].numpy()
    for h, c in zip(history.split(4096), cut.split(4096)):       # read only the k events before the target
        h, position = h[:, None], c[:, None] - k + torch.arange(k)
        logits = model(data.events[h, position], data.cats[h, position], data.nums[h, position])
        out.append(logits[:, -1].softmax(-1).cpu())
    return torch.cat(out).numpy()


# ------------------------------------------------------------------ only for two ablations

def cut_into_windows(batch, k, rng):
    """Cut the histories into windows of k events, so the model never sees more than k events.

    The windows overlap by half and only the second half of each window has targets. So every position
    is still a target exactly once, and all values of k get the same amount of training.
    """
    step = max(1, k // 2)
    left = k - step + int(rng.integers(step))                  # random start

    def windows(x, padding=0):
        sides = (left, k) if x.ndim == 2 else (0, 0, left, k)
        return F.pad(x, sides, value=padding).unfold(1, k, step).movedim(-1, 2).flatten(0, 1)

    second_half = torch.arange(k, device=batch.use.device) >= k - step
    return Batch(windows(batch.events, PADDING), windows(batch.cats), windows(batch.nums), windows(batch.target),
                 windows(batch.gap), use=windows(batch.use) & second_half)


def keep_one_target(batch):
    """Keep one random target per history."""
    chance = torch.where(batch.use, torch.rand(batch.use.shape, device=batch.use.device), -1)
    chosen = F.one_hot(chance.argmax(dim=1), batch.use.shape[1]).bool()
    return replace(batch, use=batch.use & chosen)
