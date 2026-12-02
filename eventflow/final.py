"""Part B - final model selection, single test evaluation, and error analysis.

1. Load validation/test probabilities saved by gbm.py and run_deep.py.
2. On VALIDATION only: pick ensemble weights (grid over the simplex, step 0.1) and a
   temperature that rescales the ensemble's confidence.
3. Evaluate every model and the chosen ensemble ONCE on the test set.
4. Error analysis of the final model on validation and test:
   per-class loss, confusion matrix, loss by prefix length, calibration curve, worst cases.

Run:  python -m eventflow.final
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ARTIFACT_DIR, EPS, FIG_DIR, RESULTS_DIR, accuracy, log_experiment, log_loss
from .data import EVENTS, N_CLASSES, load_all

MODELS = ["gbm", "gru", "transformer"]


def temp_scale(p, T):
    lp = np.log(np.clip(p, EPS, 1)) / T
    lp -= lp.max(1, keepdims=True)
    q = np.exp(lp)
    return q / q.sum(1, keepdims=True)


def blend(probs, w):
    return sum(wi * probs[m] for wi, m in zip(w, MODELS) if wi > 0)


def main():
    d = load_all()
    yva, yte = d["va_y"], d["te_y"]
    P = {m: np.load(ARTIFACT_DIR / f"probs_{m}.npz") for m in MODELS}
    pva = {m: P[m]["val"] for m in MODELS}
    pte = {m: P[m]["test"] for m in MODELS}

    # --- ensemble weights + temperature chosen on validation only
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=3) if abs(sum(w) - 1) < 1e-6]
    scores = [(log_loss(yva, blend(pva, w)), w) for w in grid]
    best_loss, best_w = min(scores)
    temps = np.arange(0.7, 1.31, 0.02)
    tl = [log_loss(yva, temp_scale(blend(pva, best_w), T)) for T in temps]
    best_T = float(temps[int(np.argmin(tl))])
    choice = dict(weights=dict(zip(MODELS, map(float, np.round(best_w, 2)))), temperature=round(best_T, 2))
    (RESULTS_DIR / "final_ensemble.json").write_text(json.dumps(choice, indent=2))
    print("chosen on validation:", choice)

    final_va = temp_scale(blend(pva, best_w), best_T)
    final_te = temp_scale(blend(pte, best_w), best_T)

    # --- single test evaluation
    rows = []
    for m in MODELS:
        rows.append((m, log_loss(yva, pva[m]), log_loss(yte, pte[m]), accuracy(yte, pte[m])))
    for pair in [("gbm", "gru"), ("gru", "transformer")]:
        w = [0.5 if m in pair else 0 for m in MODELS]
        rows.append(("avg " + "+".join(pair), log_loss(yva, blend(pva, w)), log_loss(yte, blend(pte, w)),
                     accuracy(yte, blend(pte, w))))
    rows.append(("final ensemble", log_loss(yva, final_va), log_loss(yte, final_te), accuracy(yte, final_te)))
    for name, lv, lt, at in rows:
        log_experiment("B", name, "final test evaluation", "test", lt, at, f"val={lv:.4f}")
    pd.DataFrame(rows, columns=["model", "val_logloss", "test_logloss", "test_accuracy"]).to_csv(
        RESULTS_DIR / "final_results.csv", index=False, float_format="%.4f")
    np.savez(ARTIFACT_DIR / "probs_final.npz", val=final_va, test=final_te)

    error_analysis(d, final_va, yva, "val")
    error_analysis(d, final_te, yte, "test")


def error_analysis(d, p, y, split):
    seqs = d["va"] if split == "val" else d["te"]
    nll = -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))
    pred = p.argmax(1)
    out = []
    # per true class
    pc = pd.DataFrame({"true": [EVENTS[i] for i in y], "nll": nll, "correct": pred == y})
    per_class = pc.groupby("true").agg(n=("nll", "size"), mean_logloss=("nll", "mean"),
                                       accuracy=("correct", "mean")).sort_values("mean_logloss")
    per_class["share_of_total_loss"] = pc.groupby("true").nll.sum() / nll.sum()
    out.append(f"Per-class loss ({split}):\n" + per_class.round(3).to_string())
    # by prefix length
    L = np.array([len(s.events) for s in seqs])
    bins = pd.cut(L, [89, 120, 150, 180, 220])
    out.append(f"\nLoss by prefix length ({split}):\n" + pd.DataFrame({"len": bins, "nll": nll}).groupby(
        "len", observed=True).nll.agg(["size", "mean"]).round(3).to_string())
    # by previous event
    prev = np.array([EVENTS[s.events[-1]] for s in seqs])
    out.append(f"\nLoss by LAST observed event ({split}):\n" + pd.DataFrame({"prev": prev, "nll": nll}).groupby(
        "prev").nll.agg(["size", "mean"]).sort_values("mean").round(3).to_string())
    # confidence
    conf = p.max(1)
    out.append(f"\nConfidently wrong (max prob > 0.6 and wrong): {np.mean((conf > 0.6) & (pred != y)):.3f} "
               f"of samples, causing {nll[(conf > 0.6) & (pred != y)].sum() / nll.sum():.3f} of total loss")
    out.append(f"Mean probability on the true class: {np.exp(-nll).mean():.3f}; accuracy {np.mean(pred == y):.3f}")
    # most common confusions
    cm = pd.crosstab(pd.Series([EVENTS[i] for i in y], name="true"), pd.Series([EVENTS[i] for i in pred], name="pred"))
    conf_pairs = [(cm.loc[a, b], a, b) for a in cm.index for b in cm.columns if a != b]
    conf_pairs.sort(reverse=True)
    out.append("\nMost frequent confusions (true -> predicted):")
    out += [f"  {a} -> {b}: {n}" for n, a, b in conf_pairs[:8]]
    text = "\n".join(out)
    (RESULTS_DIR / f"error_analysis_{split}.txt").write_text(text + "\n")
    print(text)

    # figure: confusion matrix (row-normalised) + calibration
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    full = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(full, (y, pred), 1)
    full = full / np.maximum(full.sum(1, keepdims=True), 1)
    im = ax[0].imshow(full, cmap="Blues", vmin=0, vmax=1)
    ax[0].set_xticks(range(N_CLASSES)); ax[0].set_xticklabels([e[:9] for e in EVENTS], rotation=90, fontsize=7)
    ax[0].set_yticks(range(N_CLASSES)); ax[0].set_yticklabels([e[:9] for e in EVENTS], fontsize=7)
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true"); ax[0].set_title(f"Confusion matrix ({split}, row-normalised)")
    fig.colorbar(im, ax=ax[0])
    # calibration over all (sample, class) pairs
    onehot = np.eye(N_CLASSES)[y]
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p.ravel(), edges) - 1, 0, 9)
    mp = [p.ravel()[idx == b].mean() if np.any(idx == b) else np.nan for b in range(10)]
    fo = [onehot.ravel()[idx == b].mean() if np.any(idx == b) else np.nan for b in range(10)]
    ax[1].plot([0, 1], [0, 1], "k--", lw=1); ax[1].plot(mp, fo, "o-")
    ax[1].set_xlabel("predicted probability"); ax[1].set_ylabel("observed frequency")
    ax[1].set_title(f"Calibration ({split})")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"error_analysis_{split}.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
