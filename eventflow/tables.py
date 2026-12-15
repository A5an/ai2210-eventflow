"""Numbers and tables of the report, built from the saved results (nothing is typed by hand).

  results/ablations.csv      every ablation against its reference, with a 95% interval
  report/numbers.tex         one LaTeX macro for every number quoted in the text
  report/tables/*.tex        the tables

Run:  python -m eventflow.tables       # after all experiments (needs outputs/val_nll/)
"""
import json
import re

import numpy as np
import pandas as pd

from .common import RESULTS_DIR, ROOT, SEED, paired_difference
from .data import load_data
from .evaluate import compare, saved_nll
from .features import GROUPS, N_FEATURES, NAMES

REPORT = ROOT / "report"
MACROS = {}


def macro(name, value, digits=3, sign=False, percent=False):
    r"""Register \name for use in the report text."""
    assert name.isalpha() and name not in MACROS, name
    if not isinstance(value, str):
        value = f"{100 * value:.{digits}f}\\%" if percent else f"{value:{'+' if sign else ''}.{digits}f}"
        if sign:
            value = f"${value}$"
    MACROS[name] = value


def tex_table(name, header, rows, spec):
    """Write a booktabs table. Rows are lists of strings; None inserts a rule."""
    lines = [r"\begin{tabular}{%s}" % spec, r"\toprule", " & ".join(header) + r"\\", r"\midrule"]
    lines += [r"\midrule" if r is None else " & ".join(r) + r"\\" for r in rows]
    (REPORT / "tables").mkdir(parents=True, exist_ok=True)
    (REPORT / "tables" / f"{name}.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def change(diff, lo, hi, digits=3):
    return rf"${diff:+.{digits}f}$ {{\footnotesize[${lo:+.{digits}f}$, ${hi:+.{digits}f}$]}}"


def read_log():
    """Latest row of every experiment, with the seed split off from its name."""
    log = pd.read_csv(RESULTS_DIR / "experiments.csv").drop_duplicates(["model", "experiment", "split"], keep="last")
    parts = log.experiment.str.extract(r"^(?P<name>.*?)(?:, seed=(?P<seed>\d+))?$")
    return log.assign(name=parts.name, seed=parts.seed)


# ------------------------------------------------------------------ ablations

def ablation_table(val):
    """Change in loss against the reference. Runs with several seeds are compared seed by seed."""
    log = read_log()
    log = log[log.split == "val"]
    best = {m: json.loads((RESULTS_DIR / f).read_text())["experiment"] for m, f in
            (("gbm", "gbm_best_params.json"),)}
    rows = []
    for model in ("gbm", "gru", "transformer"):
        runs = log[(log.model == model) & log.name.str.startswith("ablation: ")]
        for name, g in runs.groupby("name", sort=False):
            if model == "gbm":
                a, b = saved_nll(model, name), saved_nll(model, best["gbm"])
                seeds = [a - b]
            else:
                seeds = [saved_nll(model, f"{name}, seed={s}") - saved_nll(model, f"final, seed={s}") for s in g.seed]
            diff, lo, hi = paired_difference(np.mean(seeds, axis=0), np.zeros(len(val.y)), val.idx, val.w)
            per_seed = [np.average(s, weights=val.w) for s in seeds]
            rows.append(dict(model=model, experiment=name.replace("ablation: ", ""), seeds=len(seeds),
                             logloss=g.logloss.mean(), change=diff, ci_low=lo, ci_high=hi,
                             seed_min=min(per_seed), seed_max=max(per_seed)))
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS_DIR / "ablations.csv", index=False, float_format="%.5f")
    return t.set_index(["model", "experiment"])


# ------------------------------------------------------------------ tables

FEATURE_TEXT = {
    "recency": "steps and time since each event type last happened & phases and the maintenance schedule",
    "decay": "event counts that lose half of their weight every 3, 10 or 30 events & "
             "a soft memory of the current phase",
    "counts": "share of each event in the last 10, last 50 and all events & phase and long-term habits of the system",
    "lags": "the last five events & short patterns",
    "sensors": "last value, short and long averages, slope, missing values & sensors may move before a warning",
    "context": "severity, shift, operator, device, firmware, position & systems and shifts may differ",
    "gaps": "last gaps, averages over 5, 20 and all events, trend & faster events may mean trouble",
    "relative": "sensor values minus the system's own average & sensors mostly describe the system",
}


def feature_table(abl):
    gbm = abl.loc["gbm"]
    order = sorted(GROUPS, key=lambda g: -gbm.change[f"without {g}"])
    rows = []
    for g in order:
        r = gbm.loc[f"without {g}"]
        rows.append([rf"\textbf{{{g}}} ({len(NAMES[g])})", FEATURE_TEXT[g], change(r.change, r.ci_low, r.ci_high, 4)])
        macro(f"Without{g.capitalize()}", r.change, sign=True)
    r = gbm.loc["with relative"]
    rows += [None, [rf"\textbf{{adding}} relative ({len(NAMES['relative'])})", FEATURE_TEXT["relative"],
                    change(r.change, r.ci_low, r.ci_high, 4)]]
    tex_table("features", ["Group (size)", "What it contains", "Why we expected it to help", "Change without it"], rows,
              r"@{}L{2.2cm}L{5.3cm}L{4.0cm}l@{}")
    macro("WithRelative", r.change, sign=True)
    macro("OnlyLags", gbm.logloss["only lags"])
    macro("OnlyEvents", gbm.change["only lags, counts, recency, decay"], sign=True)
    macro("FivePrefixes", gbm.logloss["5 training prefixes per history"])
    macro("TwentyPrefixes", gbm.logloss["20 training prefixes per history"])
    macro("FortyPrefixes", json.loads((RESULTS_DIR / "gbm_best_params.json").read_text())["val_logloss"])


# How a setting is written in the tuning table, and the reference setting of each family.
SETTING = {"lr": "learning rate {}", "leaves": "{} leaves", "l2": "L2 {}", "d": "width {}", "layers": "{} layers",
           "dropout": "dropout {}", "epochs": "{} epochs"}


def tuning_table(log):
    """Three families side by side, best setting first, each written as its difference from a reference."""
    def column(model, reference):
        t = log[(log.model == model) & log.name.str.startswith("tune ")].sort_values("logloss")
        macro(f"Tune{model.capitalize()}Best", t.logloss.min(), 4)
        macro(f"Tune{model.capitalize()}Worst", t.logloss.max(), 4)
        macro(f"Tune{model.capitalize()}N", str(len(t)))
        ref, cells = dict(re.findall(r"(\w+)=([\d.]+)", reference)), []
        for name, loss in zip(t.name, t.logloss):
            setting = dict(re.findall(r"(\w+)=([\d.]+)", name))
            diff = [SETTING[k].format(f"{float(v):g}") for k, v in setting.items() if v != ref[k]]
            text = ", ".join(["LSTM cells"] * ("lstm" in name) + diff).replace("1 layers", "1 layer") or "reference"
            bold = r"\textbf{%s}" if not cells else "%s"
            cells.append((bold % text, bold % f"{loss:.4f}"))
        head = ", ".join(SETTING[k].format(f"{float(v):g}") for k, v in ref.items())
        return head, cells

    cols = [column("gbm", "lr=0.1 leaves=31 l2=10.0"),
            column("gru", "d=256 layers=2 dropout=0.3 lr=0.003 epochs=20"),
            column("transformer", "d=128 layers=4 dropout=0.2 lr=0.002 epochs=40")]
    rows = [sum(([r"\multicolumn{2}{@{}L{4.9cm}}{\emph{Reference: %s}}" % head] for head, _ in cols), []), None]
    for i in range(max(len(c) for _, c in cols)):
        rows.append(sum(([*c[i]] if i < len(c) else ["", ""] for _, c in cols), []))
    header = [r"\multicolumn{2}{@{}l}{\textbf{%s}}" % n for n in
              ("Gradient boosting", "Recurrent network (GRU)", "Transformer")]
    tex_table("tuning", header, rows, r"@{}lr@{\hspace{14pt}}lr@{\hspace{14pt}}lr@{}")


RESULT_NAMES = {
    "uniform": "Uniform, 1/14 for every event", "transition": "Transition table (previous event)",
    "logreg": "Logistic regression, current event only",
    "logreg-all": f"Logistic regression, all {N_FEATURES} features",
    "gbm": "Gradient boosting", "transformer": "Transformer (3 seeds)", "gru": "GRU (3 seeds)",
    "ensemble": "Final mix",
}


def results_table(log):
    test = pd.read_csv(RESULTS_DIR / "final_results.csv").set_index("model")
    name = {"gbm": "final, all training prefixes", "gru": "final, average of 3 seeds",
            "transformer": "final, average of 3 seeds", "ensemble": "final ensemble (chosen on validation)"}
    rows = []
    for m, text in RESULT_NAMES.items():
        v = log[(log.model == m) & (log.split == "val")]
        v = (v[v.name == name[m]] if m in name else v).iloc[-1]
        t = test.loc[m]
        key = "".join(w.capitalize() for w in m.split("-"))
        macro(f"Val{key}", v.logloss)
        macro(f"Test{key}", t.test_logloss)
        macro(f"TestSe{key}", t.test_se)
        macro(f"TestAcc{key}", t.test_accuracy, 1, percent=True)
        vs = "" if m == "ensemble" else change(t.minus_ensemble, t.ci_low, t.ci_high)
        cells = [text, rf"{v.logloss:.3f} $\pm$ {v.se:.3f}", rf"{t.test_logloss:.3f} $\pm$ {t.test_se:.3f}",
                 rf"{100 * t.test_accuracy:.1f}\%"]
        if m == "ensemble":
            rows.append(None)
            cells = [rf"\textbf{{{c}}}" for c in cells]
        rows.append(cells + [vs])
        if m == "uniform":
            rows[-1][1] = f"{v.logloss:.3f}"
            rows[-1][2] = f"{t.test_logloss:.3f}"
    tex_table("results", ["Model", "Validation", "Test", "Test accuracy", "Test, minus final mix"], rows, "@{}lcccc@{}")


GEN_ROWS = [   # column of generation_diagnostics.csv, text, digits, marker
    ("js_events", r"JS of event frequencies", 4, r"$\downarrow$"),
    None,
    ("js_bigrams", r"JS of pairs of events", 4, r"$\downarrow$"),
    ("js_trigrams", r"JS of triples of events", 4, r"$\downarrow$"),
    ("js_bursts", r"JS of burst lengths", 4, r"$\downarrow$"),
    None,
    ("recurrence_gap", r"error in P(same event again), lags 5--25", 3, r"$\downarrow$"),
    ("ks_dominant_share", r"KS of the share of the main event", 3, r"$\downarrow$"),
    ("classifier_auc", r"AUC of a real-or-generated classifier", 3, r"$\downarrow$"),
    ("prefix_gain", r"how much better it fits its own prefix", 3, r"$\uparrow$"),
    None,
    ("distinct_4grams", r"distinct 4-grams (share)", 3, ""),
    ("longest_training_match", r"longest piece found in training (events)", 1, ""),
    ("duplicate_rate", r"identical samples from one prefix", 3, r"$\downarrow$"),
    None,
    ("gap_wasserstein", r"Wasserstein distance of time gaps", 3, r"$\downarrow$"),
    ("duration_ks", r"KS of the time that 30 events take", 3, r"$\downarrow$"),
]
GEN_ASPECT = {"js_events": "Marginal", "js_bigrams": "Local order", "recurrence_gap": "Long range",
              "distinct_4grams": "Diversity, memory", "gap_wasserstein": "Timing"}


def generation_table():
    g = pd.read_csv(RESULTS_DIR / "generation_diagnostics.csv").set_index("generator")
    cols = ["gru T=1.0", "gru T=0.8", "gru T=1.2", "markov", "unigram", "real"]
    rows = []
    for entry in GEN_ROWS:
        if entry is None:
            rows.append(None)
            continue
        key, text, digits, mark = entry
        cell = lambda v: "--" if pd.isna(v) else f"{v:.{digits}f}"
        values = [cell(g.loc[c, key]) for c in cols]
        values[0] = rf"\textbf{{{values[0]}}}"
        aspect = rf"\textbf{{{GEN_ASPECT[key]}}}" if key in GEN_ASPECT else ""
        rows.append([aspect, f"{text} {mark}".strip(), *values])
        words = "".join(w.capitalize() for w in re.sub(r"\d", "", key).split("_"))
        for c, tag in (("gru T=1.0", "Gru"), ("markov", "Markov"), ("unigram", "Unigram"), ("real", "Real")):
            if not pd.isna(g.loc[c, key]):
                macro(f"Gen{words}{tag}", g.loc[c, key], digits)
    macro("GenOwn", g.loc["gru T=1.0", "js_own_future"])
    macro("GenOwnIfTrue", g.loc["gru T=1.0", "js_own_future_if_true"])
    macro("GenGapMean", g.loc["gru T=1.0", "gap_mean"], 2)
    macro("GenGapMeanReal", g.loc["real", "gap_mean"], 2)
    macro("GenCopies", g.loc["gru T=1.0", "copies_of_training_window"], 1, percent=True)
    macro("GenAucCold", g.loc["gru T=0.8", "classifier_auc"])
    macro("GenAucHot", g.loc["gru T=1.2", "classifier_auc"])
    long = json.loads((RESULTS_DIR / "generation_structure.json").read_text())["long"]
    macro("LongHistories", str(long["histories"]))
    for key, tag in (("gru", "Gru"), ("markov", "Markov"), ("real", "Real")):
        macro(f"LongJs{tag}", long[key]["js_events_by_block"][-1], 4)        # events 76 to 100
        macro(f"LongAuc{tag}", long[key]["classifier_auc"])
        macro(f"LongReturn{tag}", long[key]["recurrence"][49])               # 50 events later
    header = ["", "Diagnostic", r"\textbf{GRU}", r"$T\!=\!0.8$", r"$T\!=\!1.2$", "Markov", "Indep.", "Real"]
    tex_table("generation", header, rows, "@{}llcccccc@{}")


# ------------------------------------------------------------------ single numbers

def other_numbers(d, log, abl):
    val = d.val
    for m, name in (("gru", "Gru"), ("transformer", "Tf")):
        one = log[(log.model == m) & (log.name == "final") & (log.split == "val")]
        macro(f"Val{name}One", one.logloss.mean())
        macro(f"SeedSpread{name}", one.logloss.max() - one.logloss.min())
    macro("ValGenerator", log[log.model == "gru-generator"].logloss.iloc[-1])
    macro("ValSe", log[(log.model == "gru") & (log.name == "final")].se.mean())
    macro("NumVal", f"{len(val.y):,}")
    macro("NumFeatures", str(N_FEATURES))

    # what would the error be with one random cut per history?
    nll, rng = saved_nll("gru", f"final, seed={SEED}"), np.random.default_rng(SEED)
    one = nll[[rng.choice(np.flatnonzero(val.idx == i)) for i in range(len(val.seqs))]]
    macro("OneCutSe", one.std() / np.sqrt(len(one)))

    # final models against each other, on the same validation predictions
    final = {"gbm": "final, all training prefixes", "gru": "final, average of 3 seeds",
             "transformer": "final, average of 3 seeds", "ensemble": "final ensemble (chosen on validation)"}
    for a, b, name in (("transformer", "gru", "TfGru"), ("gbm", "gru", "GbmGru"), ("ensemble", "transformer", "MixTf")):
        diff, lo, hi = compare((a, final[a]), (b, final[b]), val)
        macro(f"Diff{name}", f"${diff:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]")
        macro(f"Diff{name}Abs", abs(diff))
        gap = (lo, hi) if diff > 0 else (-hi, -lo)                  # interval of the size of the difference
        macro(f"Diff{name}AbsCi", f"{gap[0]:.3f} to {gap[1]:.3f}")

    gru, tf = abl.loc["gru"], abl.loc["transformer"]
    for key, name in (("no sensors", "DeltaNoSensors"), ("no time gaps", "DeltaNoGaps"),
                      ("event types only", "DeltaEventsOnly"), ("with context columns", "DeltaContext"),
                      ("with recency inputs", "DeltaRecencyInput"), ("one target per history", "DeltaOneTarget"),
                      ("25% of the training histories", "DeltaQuarterData"),
                      ("50% of the training histories", "DeltaHalfData")):
        macro(name, gru.change[key], sign=True)
        macro(f"{name}Abs", abs(gru.change[key]))
        macro(f"{name}Low", gru.ci_low[key], sign=True)
        macro(f"{name}High", gru.ci_high[key], sign=True)
    for k, word in ((1, "One"), (2, "Two"), (5, "Five"), (10, "Ten"), (20, "Twenty"), (40, "Forty"), (80, "Eighty")):
        macro(f"Ctx{word}", gru.logloss[f"last {k} events only"])
        macro(f"DeltaCtx{word}", gru.change[f"last {k} events only"], sign=True)
    macro("DeltaContextTfAbs", abs(tf.change["with context columns"]))
    macro("TfAbsolute", tf.logloss["absolute positions"])
    macro("DeltaRelative", tf.change["absolute positions"])

    eda = json.loads((RESULTS_DIR / "eda_numbers.json").read_text())
    for order, word in ((1, "One"), (2, "Two"), (3, "Three"), (4, "Four")):
        macro(f"Ngram{word}", eda[f"ngram_{order}"], 2)
    macro("InfoSeverity", eda["info_severity"], 1)
    macro("MissingRows", eda["missing_rows"], 0, percent=True)
    macro("SpikeMin", eda["spike_min"], 1, percent=True)
    macro("SpikeMax", eda["spike_max"], 1, percent=True)
    macro("CorrTemp", eda["corr_temp_probe_b"], 2)
    macro("CorrVib", eda["corr_vibration_probe_b"], 2)
    macro("KsMinusThirty", eda["ks_minus30_p"], 2)
    macro("RepeatShare", eda["repeat_share"], 0, percent=True)

    mix = json.loads((RESULTS_DIR / "final_ensemble.json").read_text())
    nice = {"gbm": "gradient boosting", "gru": "GRU", "transformer": "Transformer"}
    macro("EnsembleText", " + ".join(f"{w:g} {nice[m]}" for m, w in sorted(mix["weights"].items(), key=lambda x: -x[1])
                                     if w > 0) + f" with temperature {mix['temperature']:g}")

    sw = pd.read_csv(RESULTS_DIR / "repeat_vs_switch_val.csv").set_index("repeat")
    for key, name in (("same as last event", "Same"), ("different from last event", "Switch")):
        macro(f"{name}Share", sw.share[key], 0, percent=True)
        macro(f"{name}Loss", sw.logloss[key], 2)
        macro(f"{name}LossShare", sw.share_of_loss[key], 0, percent=True)
    text = (RESULTS_DIR / "error_analysis_val.txt").read_text()
    macro("MeanEntropy", float(re.search(r"mean entropy\): ([\d.]+)", text).group(1)))
    wrong = re.search(r"wrong\): ([\d.]+) of predictions, ([\d.]+) of the loss", text)
    macro("SureWrong", float(wrong.group(1)), 0, percent=True)
    macro("SureWrongLoss", float(wrong.group(2)), 0, percent=True)
    macro("CostlyLoss", float(re.search(r"1% of the predictions cause ([\d.]+)", text).group(1)), 0, percent=True)
    per = pd.read_csv(RESULTS_DIR / "per_class_val.csv").set_index("true")
    for e, name in (("RECOVERY", "Recovery"), ("CONTROL_ALERT", "Alert"), ("MAINTENANCE_CHECK", "Check"),
                    ("COOLING_FAULT", "Fault")):
        macro(f"Class{name}", per.logloss[e], 2)
        macro(f"Class{name}Share", per.share_of_loss[e], 0, percent=True)
        macro(f"Class{name}Acc", per.accuracy[e], 0, percent=True)


def main():
    d = load_data()
    abl = ablation_table(d.val)
    log = read_log()
    feature_table(abl)
    tuning_table(log[log.split == "val"])
    results_table(log)
    generation_table()
    other_numbers(d, log, abl)
    lines = ["% Written by `python -m eventflow.tables`. Do not edit by hand."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in MACROS.items()]
    (REPORT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(MACROS)} numbers and 4 tables")


if __name__ == "__main__":
    main()
