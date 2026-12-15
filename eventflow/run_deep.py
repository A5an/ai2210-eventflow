"""Part B - deep model experiments.

  python -m eventflow.run_deep tune      # 1. hyper-parameters, with all inputs switched on
  python -m eventflow.run_deep ablate    # 2. one change at a time from the final setting
  python -m eventflow.run_deep final     # 3. final setting, three seeds, refit on all histories for the test set

Every run is appended to results/experiments.csv; learning curves go to results/curves/.
"""
import json
import sys
from dataclasses import asdict, replace

import numpy as np
import torch

from .common import ARTIFACT_DIR, RESULTS_DIR, SEED, set_seed
from .data import load_data
from .deep import Batchable, DeepConfig, get_device, predict_next, predict_val, train_model
from .evaluate import score_on_validation

CURVES = RESULTS_DIR / "curves"
BEST = {a: RESULTS_DIR / f"{a}_best_config.json" for a in ("gru", "transformer")}
SEEDS = (SEED, 1, 2)     # small effects need several seeds; the final networks are averages over them
TIE = 0.002              # smaller differences are within the noise between seeds

# Tuning was done with all inputs. The ablation then showed that the context columns (severity, shift,
# operator, device, firmware) make both networks worse, so the final networks do not get them.
ALL_INPUTS = ("context", "sensors", "gaps")
FINAL_INPUTS = ("sensors", "gaps")

# Each grid starts from a reference setting (first entry) and changes one or two things.
GRU = DeepConfig(arch="gru", inputs=ALL_INPUTS, d_model=256, layers=2, dropout=0.3, lr=3e-3, batch=128,
                 epochs=20)
TRANSFORMER = DeepConfig(arch="transformer", inputs=ALL_INPUTS, d_model=128, layers=4, dropout=0.2, lr=2e-3,
                         batch=64, epochs=40)
GRIDS = {
    "gru": [GRU, replace(GRU, dropout=0.1), replace(GRU, dropout=0.5), replace(GRU, dropout=0.5, epochs=40),
            replace(GRU, d_model=128, dropout=0.1), replace(GRU, d_model=384, dropout=0.5), replace(GRU, layers=1),
            replace(GRU, lr=1.5e-3), replace(GRU, arch="lstm")],
    "transformer": [TRANSFORMER, replace(TRANSFORMER, dropout=0.1), replace(TRANSFORMER, dropout=0.1, epochs=20),
                    replace(TRANSFORMER, layers=2), replace(TRANSFORMER, layers=6), replace(TRANSFORMER, lr=1e-3),
                    replace(TRANSFORMER, d_model=64, dropout=0.1), replace(TRANSFORMER, d_model=192, dropout=0.3)],
}


def label(cfg: DeepConfig) -> str:
    name = "" if cfg.arch in BEST else f"{cfg.arch} "
    return f"{name}d={cfg.d_model} layers={cfg.layers} dropout={cfg.dropout} lr={cfg.lr} epochs={cfg.epochs}"


def run(cfg: DeepConfig, d, family, name):
    """Train on the train-part, score on validation, log. Returns (loss, probabilities, model size)."""
    set_seed(cfg.seed)
    model, scaler, curve = train_model(cfg, d.tr, d.cat_sizes, d.val)
    proba = predict_val(model, Batchable(d.val.seqs, scaler, get_device()), d.val)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    name = f"{name}, seed={cfg.seed}"
    loss = score_on_validation("B", family, name, proba, d.val, f"params={n_params}")
    CURVES.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-.=" else "_" for c in f"{family}__{name}")
    (CURVES / f"{safe}.json").write_text(json.dumps(curve))
    return loss, proba, n_params


def final_config(family) -> DeepConfig:
    """Best tuned setting, with the final inputs."""
    return DeepConfig(**dict(json.loads(BEST[family].read_text())["config"], inputs=FINAL_INPUTS))


# ------------------------------------------------------------------ experiments

def choose(runs):
    """Index of the chosen setting: the smallest model among those within TIE of the best loss.
    runs: list of (loss, number of parameters)."""
    best = min(loss for loss, _ in runs)
    good = [i for i, (loss, _) in enumerate(runs) if loss <= best + TIE]
    return min(good, key=lambda i: (runs[i][1], runs[i][0]))


def tune(d):
    for family, grid in GRIDS.items():
        runs = [run(cfg, d, family, f"tune {label(cfg)}") for cfg in grid]
        best = choose([(loss, size) for loss, _, size in runs])
        BEST[family].write_text(json.dumps(dict(experiment=f"tune {label(grid[best])}", val_logloss=runs[best][0],
                                                config=asdict(grid[best])), indent=2))


def ablate(d):
    gru, tf = final_config("gru"), final_config("transformer")
    changes = {     # three seeds each, because these effects are small
        "no sensors": replace(gru, inputs=("gaps",)),
        "no time gaps": replace(gru, inputs=("sensors",)),
        "event types only": replace(gru, inputs=()),
        "with context columns": replace(gru, inputs=ALL_INPUTS),
        "with recency inputs": replace(gru, inputs=FINAL_INPUTS + ("recency",)),
        "one target per history": replace(gru, one_target=True),
    }
    for seed in SEEDS:
        for name, cfg in changes.items():
            run(replace(cfg, seed=seed), d, "gru", f"ablation: {name}")
        run(replace(tf, position="absolute", seed=seed), d, "transformer", "ablation: absolute positions")
        run(replace(tf, inputs=ALL_INPUTS, seed=seed), d, "transformer", "ablation: with context columns")
    for k in (1, 2, 5, 10, 20, 40, 80):
        run(replace(gru, max_context=k), d, "gru", f"ablation: last {k} events only")
    for share in (0.25, 0.5):   # same settings and epochs; more epochs only overfit (results/side_experiments.md)
        keep = np.random.default_rng(SEED).permutation(len(d.tr))[:int(share * len(d.tr))]
        run(gru, replace(d, tr=[d.tr[i] for i in np.sort(keep)]), "gru",
            f"ablation: {share:.0%} of the training histories")


def final(d):
    """Validation scores come from models trained on the train-part. The test predictions come from
    the same settings refitted on all 6,500 training histories."""
    ARTIFACT_DIR.mkdir(exist_ok=True)
    for family in BEST:
        cfg = final_config(family)
        val, test = [], []
        for seed in SEEDS:
            c = replace(cfg, seed=seed)
            val.append(run(c, d, family, "final")[1])
            model, scaler, _ = train_model(c, d.full, d.cat_sizes)
            test.append(predict_next(model, scaler, d.te))
            torch.save(model.state_dict(), ARTIFACT_DIR / f"{family}_seed{seed}.pt")
        val_mean, test_mean = np.mean(val, axis=0), np.mean(test, axis=0)
        score_on_validation("B", family, f"final, average of {len(SEEDS)} seeds", val_mean, d.val)
        np.savez(ARTIFACT_DIR / f"probs_{family}.npz", val=val_mean, test=test_mean)


def main():
    set_seed()
    what = sys.argv[1]
    d = load_data()
    {"tune": tune, "ablate": ablate, "final": final}[what](d)


if __name__ == "__main__":
    main()
