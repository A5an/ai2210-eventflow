"""Which differences between models are real?

Two runs are compared on the same validation predictions, with a 95% interval. If the interval does not
contain zero, the difference is more than luck.

Run:  python -m eventflow.compare     # after all experiments
"""
import numpy as np
import pandas as pd

from .common import RESULTS_DIR, SEED, loss_file, mean_with_error
from .data import load_data


def ablations(val):
    """Every ablation against the same model without the change. Several seeds are averaged."""
    log = pd.read_csv(RESULTS_DIR / "experiments.csv")
    log = log[log.experiment.str.startswith("ablation: ")].drop_duplicates(["model", "experiment"], keep="last")
    log[["name", "seed"]] = log.experiment.str.extract(r"ablation: (.*?)(?:, seed=(\d+))?$")
    rows = []
    for (model, name), runs in log.groupby(["model", "name"], sort=False):
        changes = []
        for run in runs.itertuples():
            reference = "tune lr=0.05 leaves=31 l2=10" if model == "gbm" else f"final, seed={run.seed}"
            changes.append(np.load(loss_file(model, run.experiment)) - np.load(loss_file(model, reference)))
        change, _, low, high = mean_with_error(np.mean(changes, axis=0), val.history, val.weight)
        per_seed = [np.average(c, weights=val.weight) for c in changes]
        rows.append(dict(model=model, experiment=name, seeds=len(runs), logloss=runs.logloss.mean(), change=change,
                         ci_low=low, ci_high=high, seed_min=min(per_seed), seed_max=max(per_seed)))
    return pd.DataFrame(rows)


def final_models(val):
    """The final models against each other, and the error we would have with one cut per history."""
    loss = {m: np.load(loss_file(m, "final")) for m in ("gbm", "gru", "transformer", "ensemble")}
    rows = [(f"{a} minus {b}", *mean_with_error(loss[a] - loss[b], val.history, val.weight))
            for a, b in (("gbm", "gru"), ("transformer", "gru"), ("ensemble", "transformer"))]
    gru, rng = np.load(loss_file("gru", f"final, seed={SEED}")), np.random.default_rng(SEED)
    one_cut = [rng.choice(np.flatnonzero(val.history == i)) for i in range(len(val.histories))]
    rows.append(("gru with one random cut per history",
                 *mean_with_error(gru[one_cut], np.arange(len(one_cut)), np.ones(len(one_cut)))))
    return pd.DataFrame(rows, columns=["comparison", "value", "se", "ci_low", "ci_high"])


if __name__ == "__main__":
    val = load_data().val
    for file, table in (("ablations.csv", ablations(val)), ("model_comparison.csv", final_models(val))):
        table.to_csv(RESULTS_DIR / file, index=False, float_format="%.5f")
        print(table.round(4).to_string(index=False), "\n")
