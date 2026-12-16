"""All experiments with the neural networks.

Run:  python -m eventflow.run_deep tune      # compare settings
      python -m eventflow.run_deep ablate    # change one thing at a time
      python -m eventflow.run_deep final     # three seeds, predictions for the test set

Every run adds a row to results/experiments.csv and its learning curve to results/learning_curves.csv.
"""
import sys
from dataclasses import replace

import numpy as np

from .common import SEED, append_rows, save_probabilities, score
from .data import load_data
from .deep import Config, Tensors, predict, train_model

SEEDS = (42, 1, 2)

# The final settings. Settings within 0.002 of the best one count as a tie (that is the noise between
# seeds), and then we take the smallest model.
GRU = Config("gru", d_model=256, layers=2, dropout=0.3, lr=0.003, batch=128, epochs=20)
TRANSFORMER = Config("transformer", d_model=128, layers=4, dropout=0.2, lr=0.002, batch=64, epochs=40)

# What we changed during tuning. The first line of each list is the final setting itself.
TUNING = [
    (GRU, [{}, dict(dropout=0.1), dict(dropout=0.5), dict(dropout=0.5, epochs=40), dict(d_model=128, dropout=0.1),
           dict(d_model=384, dropout=0.5), dict(layers=1), dict(lr=0.0015), dict(arch="lstm")]),
    (TRANSFORMER, [{}, dict(dropout=0.1), dict(dropout=0.1, epochs=20), dict(layers=2), dict(layers=6),
                   dict(lr=0.001), dict(d_model=64, dropout=0.1), dict(d_model=192, dropout=0.3)]),
]
WITH_CONTEXT = ("context", "sensors", "gaps")      # tuning still used the context columns


def run(d, cfg, experiment):
    """Train on the train part, score on validation, write the log. Returns the probabilities."""
    model, scaler, curve = train_model(cfg, d.train, d.cat_sizes, d.val)
    proba = predict(model, Tensors(d.val.histories, scaler, cfg.inputs), d.val)
    family = "transformer" if cfg.arch == "transformer" else "gru"
    experiment = f"{experiment}, seed={cfg.seed}"
    size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    score(family, experiment, proba, d.val, notes=f"params={size}")
    append_rows("learning_curves.csv", [dict(model=family, experiment=experiment, **row) for row in curve])
    return proba


def tune(d):
    for base, changes in TUNING:
        for change in changes:
            cfg = replace(base, inputs=WITH_CONTEXT, **change)
            run(d, cfg, f"tune {'lstm ' if cfg.arch == 'lstm' else ''}d={cfg.d_model} layers={cfg.layers} "
                        f"dropout={cfg.dropout} lr={cfg.lr} epochs={cfg.epochs}")


def ablate(d):
    for seed in SEEDS:      # these effects are small, so we use three seeds
        gru, transformer = replace(GRU, seed=seed), replace(TRANSFORMER, seed=seed)
        run(d, replace(gru, inputs=("gaps",)), "ablation: no sensors")
        run(d, replace(gru, inputs=("sensors",)), "ablation: no time gaps")
        run(d, replace(gru, inputs=()), "ablation: event types only")
        run(d, replace(gru, inputs=WITH_CONTEXT), "ablation: with context columns")
        run(d, replace(gru, inputs=("sensors", "gaps", "recency")), "ablation: with recency inputs")
        run(d, replace(gru, one_target=True), "ablation: one target per history")
        run(d, replace(transformer, position="absolute"), "ablation: absolute positions")
        run(d, replace(transformer, inputs=WITH_CONTEXT), "ablation: with context columns")
    for k in (1, 2, 5, 10, 20, 40, 80):
        run(d, replace(GRU, max_context=k), f"ablation: last {k} events only")
    for share in (0.25, 0.5):
        order = np.random.default_rng(SEED).permutation(len(d.train))
        part = np.sort(order[:int(share * len(d.train))])
        run(replace(d, train=[d.train[i] for i in part]), GRU, f"ablation: {share:.0%} of the training histories")


def final(d):
    for name, base in (("gru", GRU), ("transformer", TRANSFORMER)):
        val, test = [], []
        for seed in SEEDS:
            cfg = replace(base, seed=seed)
            val.append(run(d, cfg, "final"))
            model, scaler, _ = train_model(cfg, d.full, d.cat_sizes)      # again, on all 6,500 histories
            test.append(predict(model, Tensors(d.test.histories, scaler, cfg.inputs), d.test))
        val, test = np.mean(val, axis=0), np.mean(test, axis=0)
        score(name, "final", val, d.val, notes="average of 3 seeds")
        save_probabilities(name, val, test)


if __name__ == "__main__":
    {"tune": tune, "ablate": ablate, "final": final}[sys.argv[1]](load_data())
