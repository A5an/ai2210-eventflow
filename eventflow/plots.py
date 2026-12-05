"""All figures and markdown tables used in the report.

  python -m eventflow.plots eda      # data figures (needs only the data)
  python -m eventflow.plots models   # model / experiment figures and tables (run after the pipeline)
  python -m eventflow.plots all

Figures go to results/figures/, tables to results/tables/*.md.
Every figure is built from files written by the other scripts, so it can always be regenerated.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ARTIFACT_DIR, EPS, FIG_DIR, NUM_COLS, RESULTS_DIR
from .data import EVENTS, N_CLASSES

TAB_DIR = RESULTS_DIR / "tables"
SHORT = [e.replace("_", " ").title()[:16] for e in EVENTS]
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=120)
    plt.close(fig)
    print("saved", name)


def table(df, name, floatfmt=".4f"):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / name).write_text(df.to_markdown(index=False, floatfmt=floatfmt) + "\n")
    print("saved table", name)


# =================================================================== EDA

def eda():
    from .data import load_raw
    tr, te, lab = load_raw()
    seq = tr.sequence_id
    tr["gap"] = tr.groupby(seq).timestamp.diff()
    tr["next"] = tr.groupby(seq).event_type.shift(-1)

    # 1. class balance: train rows vs test labels
    f_tr = tr.event_type.value_counts(normalize=True).reindex(EVENTS)
    f_te = lab.next_event.value_counts(normalize=True).reindex(EVENTS).fillna(0)
    order = np.argsort(-f_tr.values)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(N_CLASSES)
    ax.bar(x - 0.2, f_tr.values[order], 0.4, label="all training events")
    ax.bar(x + 0.2, f_te.values[order], 0.4, label="test next-event labels")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[i] for i in order], rotation=45, ha="right")
    ax.set_ylabel("share"); ax.set_title("Fig. 1 - How often each event happens (14 classes, very unbalanced)")
    ax.legend(); save(fig, "eda_1_class_balance.png")
    table(pd.DataFrame({"event": EVENTS, "share_train_rows": f_tr.values, "share_test_labels": f_te.values})
          .sort_values("share_train_rows", ascending=False), "eda_class_balance.md", ".3f")

    # 2. sequence lengths
    Ltr = tr.groupby(seq).size(); Lte = te.groupby("sequence_id").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(Ltr, bins=40, alpha=0.6, label=f"train full history (median {int(Ltr.median())})")
    ax.hist(Lte, bins=40, alpha=0.6, label=f"test observed prefix (median {int(Lte.median())})")
    ax.axvspan(90, 220, color="grey", alpha=0.1, label="range of test prefixes (90-220)")
    ax.set_xlabel("number of events"); ax.set_ylabel("number of sequences")
    ax.set_title("Fig. 2 - Length of the histories"); ax.legend(); save(fig, "eda_2_lengths.png")

    # 4. transition matrix with numbers
    ct = pd.crosstab(tr.event_type, tr.next, normalize="index").reindex(index=EVENTS, columns=EVENTS).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(ct.values, cmap="Blues", vmin=0, vmax=0.75)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            v = ct.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.4 else "black")
    ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(SHORT, rotation=60, ha="right")
    ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels(SHORT); ax.grid(False)
    ax.set_xlabel("NEXT event"); ax.set_ylabel("CURRENT event")
    ax.set_title("Fig. 3 - P(next event | current event). Each row sums to 1"); fig.colorbar(im)
    save(fig, "eda_3_transition_matrix.png")

    # 5. event mix along the history
    bins = np.arange(0, 260, 10)
    tr["pos"] = pd.cut(tr.event_index, bins, include_lowest=True)
    mix = pd.crosstab(tr.pos, tr.event_type, normalize="index").reindex(columns=EVENTS).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(bins[:-1] + 5, mix.values.T, labels=SHORT, alpha=0.9,
                 colors=plt.cm.tab20(np.linspace(0, 1, N_CLASSES)))
    ax.set_xlim(5, 245); ax.set_ylim(0, 1); ax.set_xlabel("position in the history (event index)")
    ax.set_ylabel("share of events"); ax.set_title("Fig. 4 - Event mix by position: the first ~50 events look different")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7); save(fig, "eda_4_event_mix_by_position.png")

    # 10. mean sensor profile per event type (z-scored)
    prof = tr.groupby("event_type")[NUM_COLS].mean().reindex(EVENTS)
    prof = (prof - prof.mean()) / (prof.std() + 1e-9)
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(prof.values, cmap="RdBu_r", aspect="auto", vmin=-2.5, vmax=2.5)
    ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels(SHORT)
    ax.set_xticks(range(len(NUM_COLS))); ax.set_xticklabels(NUM_COLS, rotation=60, ha="right"); ax.grid(False)
    ax.set_title("Fig. 5 - Average sensor value for each event type (z-score; red = high)"); fig.colorbar(im)
    save(fig, "eda_5_sensor_profile_per_event.png")

    # 12. recency: how likely is event e next, given it last happened k steps ago
    rows = []
    for sid, g in tr.groupby(seq, sort=False):
        ev = g.event_type.to_numpy()
        last = {}
        for t in range(len(ev) - 1):
            last[ev[t]] = t
            if t % 3:  # subsample positions to keep it fast
                continue
            for e, p in last.items():
                rows.append((e, min(t - p, 30), ev[t + 1] == e))
        if len(rows) > 2_000_000:
            break
    r = pd.DataFrame(rows, columns=["e", "k", "hit"])
    fig, ax = plt.subplots(figsize=(9, 5))
    for e in ["RECOVERY", "COOLING_FAULT", "TEMP_WARNING", "VIBRATION_WARNING", "MAINTENANCE_CHECK",
              "EMERGENCY_STOP"]:
        s = r[r.e == e].groupby("k").hit.mean()
        ax.plot(s.index, s.values, marker=".", label=e)
    ax.set_xlabel("how many events ago this event type last happened (30 = 30+)")
    ax.set_ylabel("P(it happens next)"); ax.set_yscale("log")
    ax.set_title("Fig. 6 - Recency effect: an event that happened recently is much more likely next")
    ax.legend(fontsize=7); save(fig, "eda_6_recency_effect.png")

# =================================================================== models

def load_log():
    df = pd.read_csv(RESULTS_DIR / "experiments.csv")
    return df.drop_duplicates(["model", "experiment", "split"], keep="last")


def models():
    log = load_log()
    val = log[log.split == "val"]

    # --- tuning tables + bars
    for m, title in [("gbm", "Gradient boosting"), ("gru", "GRU"), ("transformer", "Transformer")]:
        t = val[(val.model == m) & val.experiment.str.startswith("tune")].copy()
        if t.empty:
            continue
        t["setting"] = t.experiment.str.replace("tune ", "")
        table(t[["setting", "logloss", "accuracy", "notes"]].sort_values("logloss"), f"tuning_{m}.md")

    # --- learning curves
    cdir = RESULTS_DIR / "curves"
    if cdir.exists():
        fin = [f for f in cdir.glob("*final*.json")]
        if fin:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for f in sorted(fin):
                h = np.array(json.loads(f.read_text()))
                arch = f.stem.split("_")[0]
                l, = ax.plot(h[:, 0], h[:, 1], "--", label=f"{arch} train")
                ax.plot(h[:, 0], h[:, 2], "-", color=l.get_color(), marker="o", label=f"{arch} validation")
            ax.set_xlabel("epoch"); ax.set_ylabel("log loss"); ax.legend()
            ax.set_title("Final deep models: train vs validation (gap = overfitting)")
            save(fig, "model_learning_curves_final.png")

    # --- ablations
    for m, ref_pat, name in [("gbm", "final (best params)", "Gradient boosting: remove one feature group"),
                             ("gru", "tune d_model=256 dropout=0.3 layers=2", "GRU: remove one input / shorten memory")]:
        a = val[(val.model == m) & val.experiment.str.contains("ablation|prefixes|seed")].copy()
        ref = val[(val.model == m) & (val.experiment == ref_pat)]
        if m == "gbm" and ref.empty:
            ref = val[(val.model == m) & val.experiment.str.startswith("tune")].nsmallest(1, "logloss")
        if a.empty or ref.empty:
            continue
        r = float(ref.logloss.iloc[0])
        a["change_vs_full"] = a.logloss - r
        a = pd.concat([pd.DataFrame({"experiment": ["FULL MODEL (reference)"], "logloss": [r], "change_vs_full": [0.0]}),
                       a[["experiment", "logloss", "change_vs_full"]]])
        table(a, f"ablation_{m}.md")
        b = a.iloc[1:].sort_values("change_vs_full")
        fig, ax = plt.subplots(figsize=(9, 0.45 * len(b) + 1.5))
        ax.barh(b.experiment.str.replace("ablation: ", ""), b.change_vs_full,
                color=["#C44E52" if v > 0 else "#55A868" for v in b.change_vs_full])
        ax.axvline(0, color="black", lw=1)
        for y, v in enumerate(b.change_vs_full):
            ax.text(v, y, f" {v:+.4f}", va="center", fontsize=8)
        ax.set_xlabel(f"change in validation log loss vs full model ({r:.4f}); red = worse")
        ax.set_title(name); save(fig, f"model_ablation_{m}.png")

    # --- GBM permutation importance
    p = RESULTS_DIR / "gbm_group_permutation_importance.json"
    if p.exists():
        imp = pd.Series(json.loads(p.read_text())).sort_values()
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.barh(imp.index, imp.values, color="#DD8452")
        ax.set_xlabel("increase in validation log loss when the group is shuffled")
        ax.set_title("Gradient boosting: which feature group matters"); save(fig, "model_gbm_group_importance.png")
        table(imp.rename("logloss_increase").reset_index().rename(columns={"index": "group"})
              .sort_values("logloss_increase", ascending=False), "gbm_group_importance.md")

    # --- overall comparison (baselines + models)
    rows = []
    for m, exp, label in [("uniform", None, "Uniform 1/14"), ("transition", None, "Transition table"),
                          ("logreg", "current record only", "LogReg (current record)"),
                          ("logreg", "all 222 features, C=0.1", "LogReg (222 features)")]:
        for split in ("val", "test"):
            s = log[(log.model == m) & (log.split == split)]
            if exp:
                s = s[s.experiment == exp]
            if not s.empty:
                rows.append((label, split, s.logloss.min()))
    fr = RESULTS_DIR / "final_results.csv"
    if fr.exists():
        f = pd.read_csv(fr)
        for _, r in f.iterrows():
            rows.append((r.model, "val", r.val_logloss)); rows.append((r.model, "test", r.test_logloss))
        table(f, "final_results.md")
    if rows:
        c = pd.DataFrame(rows, columns=["model", "split", "logloss"]).drop_duplicates(["model", "split"], keep="last")
        c = c.pivot(index="model", columns="split", values="logloss").sort_values("val", ascending=False)
        fig, ax = plt.subplots(figsize=(10, 0.5 * len(c) + 1.5))
        y = np.arange(len(c))
        ax.barh(y - 0.2, c["val"], 0.4, label="validation")
        if "test" in c:
            ax.barh(y + 0.2, c["test"], 0.4, label="test")
        for i, (v, t) in enumerate(zip(c["val"], c.get("test", c["val"]))):
            txt = f"  val {v:.3f}" + ("" if pd.isna(t) else f" / test {t:.3f}")
            ax.text(np.nanmax([v, t]), i, txt, va="center", fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels(c.index); ax.set_xlim(1.3, 3.1)
        ax.set_xlabel("log loss (lower is better)"); ax.legend(loc="upper right")
        ax.set_title("All models: validation and test log loss"); save(fig, "model_comparison.png")

    # --- per-model diagnostics from saved probabilities
    probs = {m: ARTIFACT_DIR / f"probs_{m}.npz" for m in ("gbm", "gru", "transformer", "final")}
    probs = {m: np.load(p) for m, p in probs.items() if p.exists()}
    if probs:
        from .data import load_all
        d = load_all()
        per_model_plots(d, probs)
    gen_plots()


def per_model_plots(d, probs):
    yva = d["va_y"]
    Lva = np.array([len(s.events) for s in d["va"]])
    names = list(probs)
    nll = {m: -np.log(np.clip(probs[m]["val"][np.arange(len(yva)), yva], EPS, 1)) for m in names}

    # per-class log loss
    per = pd.DataFrame({m: pd.Series(nll[m]).groupby(yva).mean() for m in names})
    per.index = [EVENTS[i] for i in per.index]
    per["n_val"] = pd.Series(yva).value_counts().sort_index().values
    table(per.reset_index().rename(columns={"index": "true event"}), "per_class_logloss_val.md", ".3f")
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(per)); w = 0.8 / len(names)
    for i, m in enumerate(names):
        ax.bar(x + i * w - 0.4 + w / 2, per[m], w, label=m)
    ax.set_xticks(x); ax.set_xticklabels([e.replace("_", " ").title() for e in per.index], rotation=45, ha="right")
    ax.set_ylabel("mean log loss on samples of this class"); ax.legend()
    ax.set_title("Validation log loss by TRUE next event (rare classes are much harder)")
    save(fig, "model_per_class_logloss.png")

    # loss by prefix length
    bins = pd.cut(Lva, [89, 110, 130, 150, 170, 190, 220])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in names:
        s = pd.Series(nll[m]).groupby(bins, observed=True).mean()
        ax.plot([str(i) for i in s.index], s.values, marker="o", label=m)
    ax.set_xlabel("length of the observed prefix"); ax.set_ylabel("validation log loss"); ax.legend()
    ax.set_title("Does a longer history help? (validation)"); save(fig, "model_loss_by_prefix_length.png")

    # calibration
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    onehot = np.eye(N_CLASSES)[yva].ravel()
    edges = np.linspace(0, 1, 11)
    for m in names:
        p = probs[m]["val"].ravel()
        idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        mp = [p[idx == b].mean() for b in range(10) if np.any(idx == b)]
        fo = [onehot[idx == b].mean() for b in range(10) if np.any(idx == b)]
        ax[0].plot(mp, fo, "o-", label=m)
    ax[0].set_xlabel("predicted probability"); ax[0].set_ylabel("how often it really happened")
    ax[0].set_title("Calibration (validation): close to the diagonal = honest probabilities"); ax[0].legend()
    best = "final" if "final" in probs else names[0]
    p = probs[best]["val"]; conf = p.max(1); ok = p.argmax(1) == yva
    ax[1].hist(conf[ok], bins=30, alpha=0.6, label="top guess correct")
    ax[1].hist(conf[~ok], bins=30, alpha=0.6, label="top guess wrong")
    ax[1].set_xlabel("probability of the top guess"); ax[1].set_ylabel("validation samples")
    ax[1].set_title(f"Confidence of the {best} model"); ax[1].legend()
    save(fig, "model_calibration.png")

    from .common import accuracy, log_loss
    summ = pd.DataFrame([dict(model=m, val_logloss=log_loss(yva, probs[m]["val"]), val_accuracy=accuracy(yva, probs[m]["val"]),
                              mean_prob_on_truth=float(np.exp(-nll[m]).mean()),
                              top3_accuracy=float(np.mean([y in np.argsort(-r)[:3] for y, r in zip(yva, probs[m]["val"])])))
                         for m in names])
    table(summ, "model_summary_val.md")

    # confusion matrix of the best model with counts
    pred = p.argmax(1)
    cm = np.zeros((N_CLASSES, N_CLASSES), int); np.add.at(cm, (yva, pred), 1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(SHORT, rotation=60, ha="right")
    ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels(SHORT); ax.grid(False)
    ax.set_xlabel("predicted (top guess)"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix, {best} model, validation (numbers = counts)"); fig.colorbar(im)
    save(fig, "model_confusion_matrix_val.png")


def gen_plots():
    p = RESULTS_DIR / "generation_diagnostics.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    table(g, "generation_diagnostics.md")
    name = g.columns[0]
    panels = [("JS_unigram", "Marginal: JS of event counts"), ("JS_bigram", "Ordering: JS of bigrams"),
              ("JS_trigram", "Ordering: JS of trigrams"), ("JS_runlength", "Bursts: JS of run lengths"),
              ("cond_gain", "Long range: follows its own prefix\n(higher = better)"),
              ("distinct4", "Diversity: distinct 4-grams"),
              ("share_10grams_seen_in_train", "Memorisation: 10-grams seen in train"),
              ("gap_wasserstein", "Timing: Wasserstein of gaps")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
    labels = g[name].astype(str).str.replace("real (half vs half)", "real vs real (noise level)", regex=False)
    for a, (c, title) in zip(axes.ravel(), panels):
        a.barh(labels, g[c], color=["#999999" if "real" in n else "#4C72B0" for n in labels])
        a.set_title(title, fontsize=9); a.tick_params(labelsize=7)
    fig.suptitle("Generation diagnostics, 200 prefixes x 10 samples x 30 steps (JS: lower = closer to real; "
                 "grey = two halves of real data)")
    save(fig, "generation_diagnostics.png")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("eda", "all"):
        eda()
    if what in ("models", "all"):
        models()
