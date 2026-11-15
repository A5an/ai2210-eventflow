"""Hand-made features for a prefix (used by the classical models).

Every feature is computed ONLY from the observed prefix, so no future information leaks.
Features are grouped so that whole groups can be switched off in ablations:

  lags     : the last 5 events (one-hot)                     -> "what just happened"
  counts   : how often each event occurred in the last 10 / 50 events and overall
  recency  : how many events ago / how much time ago each event type last occurred
  gaps     : time gaps between events (last gap, recent and long-run averages)
  sensors  : measurements of the last event, short/long averages, slope, missing flags
  context  : severity, shift, operator, device family, firmware, prefix length
"""
import numpy as np

from .common import CAT_COLS, MIN_PREFIX, NUM_COLS, SEED
from .data import EVENTS, N_CLASSES

K = N_CLASSES
N_LAGS = 5
GROUPS = ["lags", "counts", "recency", "gaps", "sensors", "context"]


def feature_names():
    names = {g: [] for g in GROUPS}
    for l in range(1, N_LAGS + 1):
        names["lags"] += [f"lag{l}_{e}" for e in EVENTS]
    for w in ("10", "50", "all"):
        names["counts"] += [f"cnt{w}_{e}" for e in EVENTS]
    names["recency"] += [f"since_n_{e}" for e in EVENTS] + [f"since_t_{e}" for e in EVENTS]
    names["gaps"] += ["gap_last", "gap_prev", "gap_mean5", "gap_mean20", "gap_mean_all",
                      "gap_ratio5", "gap_std20", "rate_last10"]
    for c in NUM_COLS:
        names["sensors"] += [f"{c}_last", f"{c}_mean5", f"{c}_diff20", f"{c}_slope10"]
    names["sensors"] += ["n_missing_last", "n_missing_10"]
    names["context"] += [f"{c}_last" for c in CAT_COLS] + ["sev_mean10", "prefix_len", "timestamp"]
    return names


_NAMES = feature_names()
ALL_NAMES = [n for g in GROUPS for n in _NAMES[g]]
GROUP_SLICES = {}
_o = 0
for _g in GROUPS:
    GROUP_SLICES[_g] = slice(_o, _o + len(_NAMES[_g]))
    _o += len(_NAMES[_g])
N_FEATURES = _o


def _nanmean(a, axis=0):
    with np.errstate(all="ignore"):
        cnt = np.sum(~np.isnan(a), axis=axis)
        s = np.nansum(a, axis=axis)
        return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def prefix_features(events, times, cats, nums) -> np.ndarray:
    """Feature vector describing the prefix (arrays of length T, last element = last observed event)."""
    T = len(events)
    out = []
    # lags
    lag = np.zeros((N_LAGS, K), np.float32)
    for l in range(N_LAGS):
        if T - 1 - l >= 0:
            lag[l, events[T - 1 - l]] = 1
    out.append(lag.ravel())
    # counts
    for w in (10, 50):
        out.append(np.bincount(events[-w:], minlength=K) / min(w, T))
    out.append(np.bincount(events, minlength=K) / T)
    # recency
    since_n = np.full(K, 300.0)
    since_t = np.full(K, 400.0)
    rev = events[::-1]
    for k in range(K):
        hit = np.flatnonzero(rev == k)
        if hit.size:
            since_n[k] = hit[0]
            since_t[k] = times[-1] - times[T - 1 - hit[0]]
    out += [since_n, since_t]
    # gaps
    g = np.diff(times) if T > 1 else np.zeros(1)
    g = g if g.size else np.zeros(1)
    gm_all = g.mean()
    gm5 = g[-5:].mean()
    out.append(np.array([g[-1], g[-2] if g.size > 1 else g[-1], gm5, g[-20:].mean(), gm_all,
                         gm5 / (gm_all + 1e-6), g[-20:].std(),
                         10.0 / (times[-1] - times[max(0, T - 11)] + 1e-6)]))
    # sensors
    last = nums[-1]
    m5 = _nanmean(nums[-5:])
    m20 = _nanmean(nums[-20:])
    mall = _nanmean(nums)
    x10 = nums[-10:]
    tt = np.arange(len(x10), dtype=np.float32)[:, None]
    ok = ~np.isnan(x10)
    with np.errstate(all="ignore"):
        tm = np.nansum(tt * ok, 0) / np.maximum(ok.sum(0), 1)
        xm = _nanmean(x10)
        cov = np.nansum((tt - tm) * (x10 - xm), 0)
        var = np.nansum(((tt - tm) ** 2) * ok, 0)
        slope = np.where(var > 0, cov / np.where(var > 0, var, 1), np.nan)
    sens = np.stack([last, m5, m20 - mall, slope], axis=1).ravel()
    out.append(sens)
    out.append(np.array([np.isnan(last).sum(), np.isnan(nums[-10:]).sum()]))
    # context
    out.append(cats[-1].astype(np.float32))
    out.append(np.array([cats[-10:, 0].mean(), T, times[-1]]))
    return np.concatenate([np.asarray(o, np.float32).ravel() for o in out])


def build_matrix(seqs):
    """One feature row per prefix (each Seq is treated as an already-cut prefix)."""
    return np.stack([prefix_features(s.events, s.times, s.cats, s.nums) for s in seqs])


def sample_training_rows(seqs, per_seq: int = 20, min_prefix: int = 30, seed: int = SEED):
    """Turn full training histories into many (prefix -> next event) examples.

    For each sequence, sample `per_seq` cut points c in [min_prefix, len-1]; prefix = [0, c),
    target = event c. Cut points below the test range are allowed on purpose: they add
    data and the prefix length is itself a feature.
    """
    rng = np.random.default_rng(seed)
    X, y, grp = [], [], []
    for i, s in enumerate(seqs):
        T = len(s.events)
        cuts = rng.choice(np.arange(min_prefix, T), size=min(per_seq, T - min_prefix), replace=False)
        for c in cuts:
            X.append(prefix_features(s.events[:c], s.times[:c], s.cats[:c], s.nums[:c]))
            y.append(s.events[c])
            grp.append(i)
    return np.stack(X), np.array(y), np.array(grp)


def select_groups(X, groups):
    """Keep only the columns that belong to the given feature groups."""
    return np.concatenate([X[:, GROUP_SLICES[g]] for g in groups], axis=1)


assert MIN_PREFIX >= 30


def cached_features(d, per_seq: int = 20):
    """Build (or load from outputs/) the feature matrices for train rows, val and test prefixes."""
    from .common import ARTIFACT_DIR
    ARTIFACT_DIR.mkdir(exist_ok=True)
    path = ARTIFACT_DIR / f"features_p{per_seq}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    Xtr, ytr, gtr = sample_training_rows(d["tr"], per_seq=per_seq)
    f = dict(Xtr=Xtr, ytr=ytr, gtr=gtr, Xva=build_matrix(d["va"]), yva=d["va_y"],
             Xte=build_matrix(d["te"]), yte=d["te_y"])
    np.savez_compressed(path, **f)
    return f
