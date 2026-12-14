"""Part B - final model choice on validation, one test evaluation, and error analysis.

1. Load the validation and test probabilities saved by baselines.py, gbm.py and run_deep.py.
2. On VALIDATION only: pick ensemble weights (grid over the simplex, step 0.1) and a temperature
   that rescales the ensemble's confidence.
3. Read the test labels (this is the only file that does) and score every model once.
4. Error analysis of the final model.

Outputs: results/final_ensemble.json, final_results.csv, test_predictions.csv, error_analysis_*.

Run:  python -m eventflow.final          # needs the saved probabilities in outputs/
      python -m eventflow.final check    # only re-scores the committed results/test_predictions.csv
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd

from .common import (ARTIFACT_DIR, EPS, EXPERIMENT_LOG, RESULTS_DIR, accuracy, bootstrap_se, log_experiment, log_loss,
                     paired_difference, sample_nll)
from .data import EVENTS, N_CLASSES, load_data, load_test_labels
from .evaluate import score_on_validation

PREDICTIONS = RESULTS_DIR / "test_predictions.csv"
MEMBERS = ["gbm", "transformer", "gru"]      # models that may enter the ensemble


def temperature_scale(p, T):
    q = np.clip(p, EPS, 1) ** (1 / T)
    return q / q.sum(axis=1, keepdims=True)


def blend(probs, weights):
    return sum(w * probs[m] for m, w in weights.items() if w > 0)


def choose_ensemble(val_probs, val):
    """Weights and temperature with the best validation log loss."""
    steps = [round(0.1 * i, 1) for i in range(11)]
    grid = [dict(zip(MEMBERS, w)) for w in itertools.product(steps, repeat=len(MEMBERS)) if abs(sum(w) - 1) < 1e-9]
    score = lambda p: log_loss(val.y, p, val.w)
    weights = min(grid, key=lambda w: score(blend(val_probs, w)))
    mixed = blend(val_probs, weights)
    T = min(np.round(np.arange(0.80, 1.21, 0.02), 2), key=lambda t: score(temperature_scale(mixed, t)))
    return weights, float(T)


def load_probabilities():
    """{model: validation probabilities}, {model: test probabilities} saved by the other scripts."""
    val_probs, test_probs = {}, dict(np.load(ARTIFACT_DIR / "test_probs_baselines.npz"))
    for path in sorted(ARTIFACT_DIR.glob("probs_*.npz")):
        z = np.load(path)
        val_probs[path.stem[len("probs_"):]], test_probs[path.stem[len("probs_"):]] = z["val"], z["test"]
    return val_probs, test_probs


def evaluate_on_test(val_probs, test_probs, val, test_y):
    groups = np.arange(len(test_y))            # one prediction per test history
    logged = pd.read_csv(EXPERIMENT_LOG).query("split == 'val'").groupby("model").logloss.last()
    nll = {m: sample_nll(test_y, p) for m, p in test_probs.items()}
    rows = []
    for m, p in test_probs.items():
        diff, lo, hi = paired_difference(nll[m], nll["ensemble"], groups)
        se = bootstrap_se(nll[m], groups)
        val_loss = log_loss(val.y, val_probs[m], val.w) if m in val_probs else logged[m]    # baselines: from the log
        rows.append(dict(model=m, val_logloss=val_loss, test_logloss=nll[m].mean(), test_se=se,
                         test_accuracy=accuracy(test_y, p), minus_ensemble=diff, ci_low=lo, ci_high=hi))
        log_experiment("B", m, "final test evaluation", "test", nll[m].mean(), se, accuracy(test_y, p))
    table = pd.DataFrame(rows).sort_values("test_logloss", ascending=False)
    table.to_csv(RESULTS_DIR / "final_results.csv", index=False, float_format="%.4f")
    print(table.round(4).to_string(index=False))


def write_predictions(ids, proba):
    out = pd.DataFrame(proba, columns=[f"prob_{e}" for e in EVENTS])
    out.insert(0, "sequence_id", ids)
    out.to_csv(PREDICTIONS, index=False, float_format="%.6f")


def check():
    """Re-score the committed predictions, so the reported test number can be verified in seconds."""
    p = pd.read_csv(PREDICTIONS)
    y = load_test_labels(p["sequence_id"])
    proba = p.drop(columns="sequence_id").to_numpy()
    print(f"{PREDICTIONS.name}: {len(p)} histories, rows sum to 1: {np.allclose(proba.sum(1), 1, atol=1e-4)}, "
          f"test log loss = {log_loss(y, proba):.4f}, accuracy = {accuracy(y, proba):.4f}")


# ------------------------------------------------------------------ error analysis

def error_analysis(seqs, cuts, y, w, proba, split):
    """Where does the loss come from? Writes results/error_analysis_<split>.txt and per-class CSV."""
    w = np.full(len(y), 1 / len(y)) if w is None else w
    nll, pred, conf = sample_nll(y, proba), proba.argmax(1), proba.max(1)
    last = np.array([s.events[c - 1] for s, c in zip(seqs, cuts)])
    entropy = -(proba * np.log(np.clip(proba, EPS, 1))).sum(1)
    df = pd.DataFrame(dict(true=np.array(EVENTS)[y], last=np.array(EVENTS)[last], cut=cuts, w=w, loss=w * nll,
                           hit=w * (pred == y), entropy=w * entropy, repeat=y == last))

    def by(key):
        g = df.groupby(key, observed=True)
        t = pd.DataFrame(dict(n=g.size(), share=g.w.sum(), logloss=g.loss.sum() / g.w.sum(),
                              accuracy=g.hit.sum() / g.w.sum(), expected_logloss=g.entropy.sum() / g.w.sum(),
                              share_of_loss=g.loss.sum() / df.loss.sum()))
        return t

    out = [f"Final model, {split}: log loss {df.loss.sum():.4f}, accuracy {df.hit.sum():.3f}",
           "Expected log loss if all predicted probabilities were exactly right (mean entropy): "
           f"{df.entropy.sum():.4f}"]
    per_class = by("true").sort_values("logloss")
    per_class.to_csv(RESULTS_DIR / f"per_class_{split}.csv", float_format="%.4f")
    out += ["\nBy true next event:", per_class.round(3).to_string()]
    switch = by("repeat").rename(index={True: "same as last event", False: "different from last event"})
    switch.to_csv(RESULTS_DIR / f"repeat_vs_switch_{split}.csv", float_format="%.4f")
    out += ["\nDoes the burst continue?", switch.round(3).to_string()]
    out += ["\nBy last observed event:", by("last").sort_values("logloss").round(3).to_string()]
    df["length"] = pd.cut(df.cut, [89, 120, 150, 180, 220])
    out += ["\nBy number of observed events:", by("length").round(3).to_string()]
    wrong = (conf > 0.6) & (pred != y)
    out += [f"\nConfidently wrong (top probability > 0.6 and wrong): {w[wrong].sum():.3f} of predictions, "
            f"{(w * nll)[wrong].sum() / df.loss.sum():.3f} of the loss"]
    costly = np.argsort(-nll)[:max(1, len(nll) // 100)]
    out += [f"\nThe most expensive 1% of the predictions cause {(w * nll)[costly].sum() / df.loss.sum():.3f} "
            f"of the loss (probability of the true event below {np.exp(-nll[costly].min()):.4f}). What happened there:"]
    worst = pd.Series([f"{EVENTS[p]} predicted with {'>' if c > 0.6 else '<'} 60%, {EVENTS[t]} happened"
                       for p, c, t in zip(pred[costly], conf[costly], y[costly])]).value_counts(normalize=True)
    out += [f"  {v:.3f}  {k}" for k, v in worst.head(8).items()]
    pairs = pd.Series(w[pred != y]).groupby([np.array(EVENTS)[y[pred != y]], np.array(EVENTS)[pred[pred != y]]]).sum()
    out += ["\nMost frequent confusions (true -> predicted, share of all predictions):"]
    out += [f"  {a} -> {b}: {v:.3f}" for (a, b), v in pairs.nlargest(8).items()]
    edges = np.linspace(0, 1, 11)
    bins = np.clip(np.digitize(proba.ravel(), edges) - 1, 0, 9)
    hit, ww = (np.eye(N_CLASSES)[y]).ravel(), np.repeat(w, N_CLASSES)
    calib = pd.DataFrame(dict(bin=bins, p=ww * proba.ravel(), hit=ww * hit, w=ww)).groupby("bin").sum()
    calib = pd.DataFrame(dict(predicted=calib.p / calib.w, observed=calib.hit / calib.w,
                              weight=calib.w / calib.w.sum()))
    calib.to_csv(RESULTS_DIR / f"calibration_{split}.csv", float_format="%.5f")
    out += ["\nCalibration (all classes):", calib.round(4).to_string()]
    text = "\n".join(out) + "\n"
    (RESULTS_DIR / f"error_analysis_{split}.txt").write_text(text)
    print(text)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        return check()
    d = load_data()
    val_probs, test_probs = load_probabilities()

    # ---- decided on validation only
    weights, T = choose_ensemble(val_probs, d.val)
    (RESULTS_DIR / "final_ensemble.json").write_text(json.dumps(dict(weights=weights, temperature=T), indent=2))
    val_probs["ensemble"] = temperature_scale(blend(val_probs, weights), T)
    test_probs["ensemble"] = temperature_scale(blend(test_probs, weights), T)
    note = " + ".join(f"{w} {m}" for m, w in weights.items() if w > 0) + f", temperature {T}"
    score_on_validation("B", "ensemble", "final ensemble (chosen on validation)", val_probs["ensemble"], d.val, note)

    # ---- the test labels are read here, after everything is fixed
    ids = [s.sid for s in d.te]
    write_predictions(ids, test_probs["ensemble"])
    test_y = load_test_labels(ids)
    evaluate_on_test(val_probs, test_probs, d.val, test_y)
    np.savez_compressed(ARTIFACT_DIR / "final_probs.npz", val=val_probs["ensemble"], test=test_probs["ensemble"])

    v = d.val
    error_analysis([v.seqs[i] for i in v.idx], v.cut, v.y, v.w, val_probs["ensemble"], "val")
    error_analysis(d.te, np.array([len(s) for s in d.te]), test_y, None, test_probs["ensemble"], "test")


if __name__ == "__main__":
    main()
