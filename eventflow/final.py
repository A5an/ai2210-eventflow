"""The final mix, the test score and the error analysis.

1. Choose the weights of the mix on the validation set.
2. Read the test labels (only here) and score every model once.
3. Look at where the final model loses on the validation set.

Run:  python -m eventflow.final          # after baselines, gbm and run_deep
      python -m eventflow.final check    # only scores results/test_predictions.csv again (seconds)
"""
import json
import sys

import numpy as np
import pandas as pd

from .common import OUTPUT_DIR, RESULTS_DIR, loss_per_row, mean_with_error, score
from .data import EVENTS, N_CLASSES, load_data, read_test_labels

MODELS = ["uniform", "transition", "logreg", "logreg-all", "gbm", "gru", "transformer"]
NAMES = np.array(EVENTS)


def mix(probs, weights):
    return sum(weight * probs[model] for model, weight in weights.items())


def rescale(proba, temperature):
    """Temperature above 1 makes the probabilities less confident, below 1 more confident."""
    proba = np.clip(proba, 1e-7, 1) ** (1 / temperature)
    return proba / proba.sum(axis=1, keepdims=True)


def choose_mix(probs, val):
    """Try all weights in steps of 0.1, then a few temperatures."""
    def log_loss(proba):
        return np.average(loss_per_row(val.y, proba), weights=val.weight)

    grid = [dict(gbm=a / 10, transformer=b / 10, gru=(10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
    weights = min(grid, key=lambda w: log_loss(mix(probs, w)))
    temperatures = np.arange(80, 122, 2) / 100
    temperature = min(temperatures, key=lambda t: log_loss(rescale(mix(probs, weights), t)))
    return weights, float(temperature)


def test_table(val_probs, test_probs, val, test):
    """Every model on the test set, and its difference to the final mix."""
    rows = []
    best = loss_per_row(test.y, test_probs["ensemble"])
    for model, proba in test_probs.items():
        losses = loss_per_row(test.y, proba)
        _, se, _, _ = mean_with_error(losses, test.history, test.weight)
        worse, _, low, high = mean_with_error(losses - best, test.history, test.weight)
        rows.append(dict(model=model, test_logloss=score(model, "final", proba, test, split="test"), test_se=se,
                         val_logloss=np.average(loss_per_row(val.y, val_probs[model]), weights=val.weight),
                         test_accuracy=(proba.argmax(axis=1) == test.y).mean(),
                         minus_ensemble=worse, ci_low=low, ci_high=high))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "final_results.csv", index=False, float_format="%.4f")


def check():
    table = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    y = read_test_labels(table.sequence_id)
    proba = table.drop(columns="sequence_id").to_numpy()
    print(f"{len(y)} test histories, log loss {loss_per_row(y, proba).mean():.4f}, "
          f"accuracy {(proba.argmax(axis=1) == y).mean():.4f}")


# ------------------------------------------------------------------ error analysis

def error_analysis(proba, val):
    w, losses, predicted = val.weight, loss_per_row(val.y, proba), proba.argmax(axis=1)
    last = np.array([val.histories[i].events[c - 1] for i, c in zip(val.history, val.cut)])
    total = (w * losses).sum()
    entropy = -(proba * np.log(np.clip(proba, 1e-7, 1))).sum(axis=1)    # the loss the model itself expects
    repeat = np.where(val.y == last, "same as last event", "different from last event")
    df = pd.DataFrame(dict(true=NAMES[val.y], repeat=repeat, share=w, logloss=w * losses,
                           accuracy=w * (predicted == val.y)))

    # loss for every true event, and for "the same event again" against "something new"
    for key, file in (("true", "per_class_val.csv"), ("repeat", "repeat_vs_switch_val.csv")):
        table = df.groupby(key).sum(numeric_only=True)
        table["share_of_loss"] = table.logloss / total
        table[["logloss", "accuracy"]] = table[["logloss", "accuracy"]].div(table.share, axis=0)
        table = table.sort_values("logloss")
        table.to_csv(RESULTS_DIR / file, float_format="%.4f")
        print(table.round(3).to_string(), "\n")

    # calibration: do events with a predicted probability of 70% happen in 70% of the cases?
    happened = np.eye(N_CLASSES)[val.y].ravel()
    p, weight = proba.ravel(), np.repeat(w, N_CLASSES)
    bins = np.minimum((p * 10).astype(int), 9)
    in_bin = np.bincount(bins, weight)
    pd.DataFrame(dict(predicted=np.bincount(bins, weight * p) / in_bin,
                      observed=np.bincount(bins, weight * happened) / in_bin,
                      share=in_bin / in_bin.sum())).to_csv(RESULTS_DIR / "calibration_val.csv", float_format="%.5f")

    # the worst predictions
    sure = (proba.max(axis=1) > 0.6) & (predicted != val.y)
    worst = np.argsort(-losses)[:len(losses) // 100]
    cases = pd.Series([f"expected {NAMES[a]}, got {NAMES[b]}" for a, b in zip(predicted[worst], val.y[worst])])
    text = (f"log loss {total:.4f}, loss that the model itself expects (entropy) {(w * entropy).sum():.4f}\n"
            f"more than 60% sure and wrong: {w[sure].sum():.3f} of the predictions, "
            f"{(w * losses)[sure].sum() / total:.3f} of the loss\n"
            f"the worst 1% of the predictions: {(w * losses)[worst].sum() / total:.3f} of the loss. What happened:\n"
            f"{cases.value_counts(normalize=True).head(8).round(3).to_string()}\n")
    (RESULTS_DIR / "error_analysis_val.txt").write_text(text)
    print(text)


def main():
    d = load_data()
    files = {m: np.load(OUTPUT_DIR / f"probs_{m}.npz") for m in MODELS}
    val_probs, test_probs = {m: f["val"] for m, f in files.items()}, {m: f["test"] for m, f in files.items()}

    # decided on validation only
    weights, temperature = choose_mix(val_probs, d.val)
    choice = dict(weights=weights, temperature=temperature)
    (RESULTS_DIR / "final_ensemble.json").write_text(json.dumps(choice, indent=2))
    for probs in (val_probs, test_probs):
        probs["ensemble"] = rescale(mix(probs, weights), temperature)
    score("ensemble", "final", val_probs["ensemble"], d.val, notes=f"{weights}, temperature {temperature}")

    # the test labels are read here, after everything is fixed
    predictions = pd.DataFrame(test_probs["ensemble"], columns=[f"prob_{e}" for e in EVENTS])
    predictions.insert(0, "sequence_id", [h.id for h in d.test.histories])
    predictions.to_csv(RESULTS_DIR / "test_predictions.csv", index=False, float_format="%.6f")
    d.test.y = read_test_labels(predictions.sequence_id)
    test_table(val_probs, test_probs, d.val, d.test)

    error_analysis(val_probs["ensemble"], d.val)


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
