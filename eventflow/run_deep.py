"""Part B - deep model experiments.

  python -m eventflow.run_deep tune gru          # small hyper-parameter grid, GRU
  python -m eventflow.run_deep tune transformer  # small hyper-parameter grid, Transformer
  python -m eventflow.run_deep ablate            # one-factor-at-a-time ablations on the best GRU
  python -m eventflow.run_deep final             # retrain best GRU + Transformer, save val/test probs

Every run is appended to results/experiments.csv; learning curves go to results/curves/.
"""
import json
import sys
from dataclasses import asdict, replace

import numpy as np
import torch

from .common import ARTIFACT_DIR, RESULTS_DIR, accuracy, log_experiment, log_loss, set_seed
from .data import load_all
from .deep import DeepConfig, encode_seq, get_device, predict_prefixes, prefix_items, train_model

BEST = {a: RESULTS_DIR / f"{a}_best_config.json" for a in ("gru", "transformer")}

GRIDS = {
    "gru": [dict(d_model=d, dropout=p, layers=2) for d in (64, 128, 256) for p in (0.1, 0.3)],
    "transformer": [dict(d_model=d, layers=l, dropout=0.1) for d in (64, 128) for l in (2, 4)]
                   + [dict(d_model=128, layers=2, dropout=0.3), dict(d_model=128, layers=2, dropout=0.1, lr=5e-4)],
}


def run(cfg, d, name, part="B"):
    set_seed(cfg.seed)
    model, best, hist, st = train_model(cfg, d["tr"], d["va"], d["va_y"], d["enc"].cat_sizes)
    p = predict_prefixes(model, prefix_items([encode_seq(s, st) for s in d["va"]], cfg), get_device())
    n_params = sum(x.numel() for x in model.parameters())
    log_experiment(part, cfg.arch, name, "val", log_loss(d["va_y"], p), accuracy(d["va_y"], p),
                   f"epochs={len(hist)} params={n_params}")
    (RESULTS_DIR / "curves").mkdir(parents=True, exist_ok=True)
    safe = name.replace(" ", "_").replace("=", "").replace(":", "").replace(",", "")
    (RESULTS_DIR / "curves" / f"{cfg.arch}_{safe}.json").write_text(json.dumps(hist))
    return model, best, st, p


def tune(arch, d):
    best = None
    for g in GRIDS[arch]:
        cfg = DeepConfig(arch=arch, **g)
        _, loss, _, _ = run(cfg, d, "tune " + " ".join(f"{k}={v}" for k, v in g.items()))
        if best is None or loss < best[0]:
            best = (loss, asdict(cfg))
    BEST[arch].write_text(json.dumps(best[1], indent=2))


def load_best(arch):
    return DeepConfig(**json.loads(BEST[arch].read_text()))


def ablate(d):
    base = load_best("gru")
    for name, change in [
        ("ablation: no sensors", dict(use_sensors=False)),
        ("ablation: no time gaps", dict(use_gaps=False)),
        ("ablation: no context categoricals", dict(use_context=False)),
        ("ablation: events only", dict(use_sensors=False, use_gaps=False, use_context=False)),
        ("ablation: last 5 events only", dict(max_context=5)),
        ("ablation: last 20 events only", dict(max_context=20)),
        ("ablation: last 60 events only", dict(max_context=60)),
    ]:
        run(replace(base, **change), d, name)
    # seed variance of the reference configuration (how big is the noise?)
    for seed in (1, 2):
        run(replace(base, seed=seed), d, f"best config seed={seed}")


def final(d):
    ARTIFACT_DIR.mkdir(exist_ok=True)
    for arch in ("gru", "transformer"):
        cfg = load_best(arch)
        model, _, st, pva = run(cfg, d, "final (best config)")
        pte = predict_prefixes(model, prefix_items([encode_seq(s, st) for s in d["te"]], cfg), get_device())
        np.savez(ARTIFACT_DIR / f"probs_{arch}.npz", val=pva, test=pte)
        torch.save({"cfg": asdict(cfg), "state": model.state_dict(), "mu": st.mu, "sd": st.sd},
                   ARTIFACT_DIR / f"{arch}_final.pt")


def main():
    set_seed()
    d = load_all()
    what = sys.argv[1]
    if what == "tune":
        tune(sys.argv[2], d)
    elif what == "ablate":
        ablate(d)
    elif what == "final":
        final(d)


if __name__ == "__main__":
    main()
