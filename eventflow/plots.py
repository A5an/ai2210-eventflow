"""All figures of the report. Every figure is built from files written by the other scripts.

  python -m eventflow.plots data      # Figure 1 (needs only the data)
  python -m eventflow.plots results   # the other figures (run after the pipeline)

Each figure is saved twice in results/figures/: .pdf (used by the report) and .png (easy to open).
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ARTIFACT_DIR, FIG_DIR, NUM_COLS, RESULTS_DIR
from .data import EVENT2ID, EVENTS, N_CLASSES, load_data

# One colour per thing, everywhere. The palette was checked for colour-blind readers.
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
INK, MUTED, GRID, AXIS, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#dcdcdc"
MODEL_COLOR = {"gru": BLUE, "transformer": ORANGE, "gbm": AQUA}
WIDTH = 6.6   # text width of the report in inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 7,
    "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def nice(event):
    return event.replace("_", " ").capitalize()


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220)
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ Figure 1: the data

def hazard(seqs, event, max_steps=45):
    """P(next event is `event` | it last happened `j` events ago), for j = 0..max_steps-1."""
    hit, n = np.zeros(max_steps), np.zeros(max_steps)
    for s in seqs:
        last = np.maximum.accumulate(np.where(s.events == event, np.arange(len(s)), -1))[:-1]
        j = np.arange(len(s) - 1) - last
        ok = (last >= 0) & (j < max_steps)
        np.add.at(n, j[ok], 1)
        np.add.at(hit, j[ok], s.events[1:][ok] == event)
    return hit / n


def repeat_lift(seqs, event, lags):
    """How much more likely than usual is `event`, `lag` steps after it happened?"""
    base = np.mean(np.concatenate([s.events for s in seqs]) == event)
    out = []
    for lag in lags:
        a = np.concatenate([s.events[:-lag] == event for s in seqs])
        b = np.concatenate([s.events[lag:] == event for s in seqs])
        out.append(b[a].mean() / base)
    return np.array(out)


def variance_explained(values, groups):
    """Share of the variance of a sensor that is explained by group averages (eta squared)."""
    ok = ~np.isnan(values)
    v, (_, g) = values[ok].astype(float), np.unique(groups[ok], return_inverse=True)
    means = np.bincount(g, v) / np.bincount(g)
    return means[g].var() / v.var()


def fig_data():
    d = load_data()
    tr = d.tr
    events = np.concatenate([s.events for s in tr])
    fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 4.0), layout="constrained")

    a = ax[0, 0]
    share = np.bincount(events, minlength=N_CLASSES) / len(events)
    order = np.argsort(share)
    a.barh([nice(EVENTS[i]) for i in order], share[order], height=0.65, color=BLUE)
    for y, i in enumerate(order):
        if y in (0, N_CLASSES - 1):
            a.text(share[i] + 0.005, y, f"{share[i]:.0%}", va="center", fontsize=6.5)
    a.set(title="(a) Classes are unbalanced", xlabel="share of training events", xlim=(0, 0.31))
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a.tick_params(axis="y", labelsize=5.6)
    a.grid(axis="y", visible=False)

    a = ax[0, 1]
    bins = np.linspace(90, 221, 14)
    n_tr, n_te = np.array([len(s) for s in d.full]), np.array([len(s) for s in d.te])
    rng = np.random.default_rng(0)
    one_cut = np.array([rng.integers(90, min(220, n - 1) + 1) for n in n_tr])
    a.hist(n_te, bins, weights=np.full(len(n_te), 1 / len(n_te)), color=PALE, rwidth=0.88, label="test prefixes")
    for x, c, l in ((n_tr - 30, BLUE, "training length minus 30"), (one_cut, ORANGE, "one random cut per history")):
        h = np.histogram(x, bins)[0] / len(x)
        a.plot((bins[:-1] + bins[1:]) / 2, h, color=c, label=l)
    a.set(title="(b) What test prefixes look like", xlabel="observed events", ylabel="share", ylim=(0, 0.215))
    a.legend(loc="upper right", handlelength=1.2)
    a.grid(axis="x", visible=False)

    a = ax[0, 2]
    lags = np.arange(1, 81)
    for e, c in (("COOLING_FAULT", RED), ("VIBRATION_WARNING", BLUE), ("RECOVERY", AQUA)):
        a.plot(lags, repeat_lift(tr, EVENT2ID[e], lags), color=c, label=nice(e))
    a.axhline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    a.text(80, 0.72, "usual rate", ha="right", color=MUTED, fontsize=6)
    a.set(title="(c) Events come in phases", xlabel="events later", ylabel="same event, times usual rate",
          ylim=(0, None))
    a.legend(handlelength=1.2)

    a = ax[1, 0]
    h = hazard(tr, EVENT2ID["MAINTENANCE_CHECK"], 33)
    a.plot(h, color=BLUE)
    a.axhline(share[EVENT2ID["MAINTENANCE_CHECK"]], color=MUTED, lw=0.9, ls=(0, (4, 3)))
    a.text(32, share[EVENT2ID["MAINTENANCE_CHECK"]] + 0.004, "usual rate", ha="right", color=MUTED, fontsize=6)
    a.set(title="(d) Checks are scheduled", xlabel="events since the last maintenance check",
          ylabel="P(next is a check)", ylim=(0, 0.26))

    a = ax[1, 1]
    nums = np.concatenate([s.nums for s in tr])
    system = np.concatenate([np.full(len(s), i) for i, s in enumerate(tr)])
    by_system = np.array([variance_explained(nums[:, j], system) for j in range(len(NUM_COLS))])
    by_event = np.array([variance_explained(nums[:, j], events) for j in range(len(NUM_COLS))])
    order = np.argsort(by_system)
    names = [NUM_COLS[j].replace("_reading", "").replace("telemetry_ch_", "telemetry ").replace("_", " ")
             for j in order]
    y = np.arange(len(order))
    a.hlines(y, by_event[order], by_system[order], color=PALE, lw=2.2)
    a.plot(by_event[order], y, "o", ms=3.6, color=ORANGE, label="event type")
    a.plot(by_system[order], y, "o", ms=3.6, color=BLUE, label="which system it is")
    a.set_yticks(y, names, fontsize=5.4)
    a.set(title="(e) Sensors describe the system", xlabel="share of sensor variance explained", xlim=(-0.02, 0.56))
    a.legend(loc="lower right", handletextpad=0.2)
    a.grid(axis="y", visible=False)

    a = ax[1, 2]
    pos = np.concatenate([np.arange(len(s)) for s in tr]) // 10
    for e, c in (("RECOVERY", AQUA), ("COOLING_FAULT", RED), ("VIBRATION_WARNING", BLUE)):
        hit = np.bincount(pos, events == EVENT2ID[e]) / np.bincount(pos)
        a.plot(np.arange(len(hit)) * 10 + 5, hit, color=c, label=nice(e))
    a.axvspan(90, 220, color=PALE, alpha=0.35, lw=0)
    a.text(155, 0.005, "test cuts", ha="center", color=MUTED, fontsize=6)
    a.set(title="(f) Histories start alike", xlabel="position in the history", ylabel="share of events",
          ylim=(0, 0.48))
    a.legend(handlelength=1.2, loc="upper center", ncols=1)
    save(fig, "fig1_data")


# ------------------------------------------------------------------ Figure 2: ablations

def forest(ax, rows):
    """Change in log loss against the reference, with 95% intervals. Right of zero = worse."""
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    for yi, r in zip(y, rows.itertuples()):
        c = MODEL_COLOR[r.model]
        ax.hlines(yi, r.ci_low, r.ci_high, color=c, lw=1.6)
        ax.plot(r.change, yi, "o", ms=4.2, color=c, mec="white", mew=0.6)
        ax.text(r.ci_high + 0.0012, yi, f"{r.change:+.3f}".replace("-", "\u2212"), va="center", fontsize=6)
    ax.set_yticks(y, FOREST_NAMES.values(), fontsize=6.2)
    ax.set_xlim(min(-0.006, rows.ci_low.min() - 0.002), rows.ci_high.max() + 0.014)
    ax.grid(axis="y", visible=False)


FOREST_NAMES = {     # (model, experiment) -> label in the figure
    ("gru", "with recency inputs"): "GRU: with recency inputs",
    ("gru", "with context columns"): "GRU: with context columns",
    ("gru", "no time gaps"): "GRU: no time gaps",
    ("gru", "no sensors"): "GRU: no sensors",
    ("gru", "event types only"): "GRU: event types only",
    ("transformer", "with context columns"): "Transformer: with context columns",
    ("transformer", "absolute positions"): "Transformer: absolute positions",
}


def fig_ablations():
    t = pd.read_csv(RESULTS_DIR / "ablations.csv").set_index(["model", "experiment"], drop=False)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.15), layout="constrained", width_ratios=[1.15, 1, 1])
    forest(ax[0], t.loc[list(FOREST_NAMES)])
    ax[0].set(title="(a) One change at a time", xlabel="change in log loss (right = worse)")

    a = ax[1]
    k = t[t.experiment.str.startswith("last ")].copy()
    k["k"] = k.experiment.str.extract(r"last (\d+)")[0].astype(int)
    k = k.sort_values("k")
    full = (k.logloss - k["change"]).mean()
    a.axhline(full, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    a.text(1, full - 0.008, f"full history: {full:.3f}", color=MUTED, fontsize=6, va="top")
    a.errorbar(k.k, k.logloss, yerr=[k["change"] - k.ci_low, k.ci_high - k["change"]], color=BLUE, marker="o",
               ms=4.2, mec="white", mew=0.6, elinewidth=1.2)
    for x, v in zip(k.k, k.logloss):
        a.text(x * 1.1, v + 0.008, f"{v:.2f}", fontsize=6)
    a.set_xscale("log")
    a.set_xticks(k.k, k.k.astype(str))
    a.minorticks_off()
    a.set(title="(b) How much history is needed?", xlabel="events the GRU may see", ylabel="validation log loss",
          ylim=(full - 0.045, k.logloss.max() + 0.04), xlim=(0.85, 120))

    a = ax[2]
    for arch, name in (("gru", "GRU"), ("transformer", "Transformer")):
        curves = [pd.DataFrame(json.loads(f.read_text())) for f in
                  sorted((RESULTS_DIR / "curves").glob(f"{arch}__final*.json"))]
        ep = curves[0].epoch
        a.plot(ep, np.mean([c.val for c in curves], axis=0), color=MODEL_COLOR[arch], label=f"{name}, validation")
        a.plot(ep, np.mean([c.train for c in curves], axis=0), color=MODEL_COLOR[arch], lw=1.0,
               ls=(0, (1.5, 1.5)), label=f"{name}, training")
    a.set(title="(c) Learning curves", xlabel="epoch", ylabel="log loss", ylim=(1.40, 1.62))
    a.legend(handlelength=1.6)
    save(fig, "fig2_ablations")


# ------------------------------------------------------------------ Figure 3: error analysis

def fig_errors():
    per = pd.read_csv(RESULTS_DIR / "per_class_val.csv").sort_values("logloss", ascending=False)
    calib = pd.read_csv(RESULTS_DIR / "calibration_val.csv")
    switch = pd.read_csv(RESULTS_DIR / "repeat_vs_switch_val.csv").set_index("repeat")
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3), layout="constrained", width_ratios=[1.35, 1, 1])

    a = ax[0]
    y = np.arange(len(per))
    a.barh(y, per.logloss, height=0.62, color=BLUE)
    for yi, v, n in zip(y, per.logloss, per.share_of_loss):
        a.text(v + 0.06, yi, f"{n:.0%}", va="center", fontsize=5.8, color=MUTED)
    a.set_yticks(y, [nice(e) for e in per.true], fontsize=6)
    a.set(title="(a) Loss by true event", xlabel="log loss (label: share of the total loss)", xlim=(0, 5.2))
    a.grid(axis="y", visible=False)

    a = ax[1]
    a.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=(0, (4, 3)))
    a.plot(calib.predicted, calib.observed, "o-", ms=4.2, mec="white", mew=0.6, color=BLUE)
    a.set(title="(b) Calibration", xlabel="predicted probability", ylabel="how often it happened", xlim=(0, 1),
          ylim=(0, 1))

    a = ax[2]
    names = ["same as last event", "different from last event"]
    rows = switch.loc[names]
    x = np.arange(2)
    a.bar(x - 0.19, rows.share, 0.34, color=PALE, label="share of predictions")
    a.bar(x + 0.19, rows.share_of_loss, 0.34, color=BLUE, label="share of the loss")
    for xi, p, q in zip(x, rows.share, rows.share_of_loss):
        a.text(xi - 0.19, p + 0.02, f"{p:.0%}", ha="center", fontsize=6)
        a.text(xi + 0.19, q + 0.02, f"{q:.0%}", ha="center", fontsize=6)
    a.set_xticks(x, ["burst goes on", "event changes"])
    a.set_yticks(np.arange(0, 1.01, 0.25))
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a.set(title="(c) Changes are the hard part", ylim=(0, 1.28))
    a.legend(loc="upper left", handlelength=1.0)
    a.grid(axis="x", visible=False)
    save(fig, "fig3_errors")


# ------------------------------------------------------------------ Figure 4: generated sequences

CODES = dict(COMPONENT_REPLACED="CR", CONTROL_ALERT="CA", COOLING_ACTIVATED="CO", COOLING_FAULT="CF",
             EMERGENCY_STOP="ES", LOAD_DECREASE="LD", LOAD_INCREASE="LI", MAINTENANCE_CHECK="MC",
             PRESSURE_WARNING="PW", RECOVERY="RE", ROUTINE_CHECK="RC", SENSOR_RESET="SR",
             TEMP_WARNING="TW", VIBRATION_WARNING="VW")
EVENT_COLOR = dict(COOLING_FAULT=(RED, "white"), RECOVERY=(AQUA, "white"), TEMP_WARNING=(YELLOW, INK),
                   VIBRATION_WARNING=(BLUE, "white"), MAINTENANCE_CHECK=(MUTED, "white"))


def strip(ax, y, x0, events):
    for j, e in enumerate(events):
        fill, text = EVENT_COLOR.get(EVENTS[e], ("#e9e9e9", INK))
        ax.add_patch(plt.Rectangle((x0 + j + 0.04, y - 0.42), 0.92, 0.84, color=fill, lw=0))
        ax.text(x0 + j + 0.5, y, CODES[EVENTS[e]], ha="center", va="center", fontsize=4.6, color=text)


def fig_generation():
    from .generation import HORIZON, example_prefixes
    d = load_data()
    z = np.load(ARTIFACT_DIR / "generated.npz")
    prefixes = [s.prefix(len(s) - HORIZON) for s in d.val.seqs]
    structure = json.loads((RESULTS_DIR / "generation_structure.json").read_text())
    fig = plt.figure(figsize=(WIDTH, 2.95), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[2.45, 1])

    a = fig.add_subplot(grid[:, 0])
    shown, y, ticks = 10, 0, []
    for i in example_prefixes(prefixes):
        for name, seq in [("real", z["real"][i]), ("sample 1", z["gru"][i, 0]), ("sample 2", z["gru"][i, 1]),
                          ("sample 3", z["gru"][i, 2])]:
            strip(a, y, 0, prefixes[i].events[-shown:])
            strip(a, y, shown + 0.6, seq)
            ticks.append((y, name))
            y -= 1
        y -= 0.5
    a.set_xlim(0, shown + 0.6 + HORIZON)
    a.set_ylim(y + 0.9, 1.1)
    a.text(0, 0.62, "end of the prefix", fontsize=6, color=MUTED)
    a.text(shown + 0.6, 0.62, "next 30 events", fontsize=6, color=MUTED)
    a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=6)
    a.set_xticks([])
    a.grid(False)
    for side in ("left", "bottom"):
        a.spines[side].set_visible(False)
    a.set_title("(a) Real and generated continuations of three held-out histories")

    styles = (("markov", ORANGE, "Markov chain"), ("real", INK, "real"), ("gru", BLUE, "GRU"))
    a = fig.add_subplot(grid[0, 1])
    long = structure["long"]
    for key, c, label in styles:
        a.plot(long["lags"], long[key]["recurrence"], color=c, label=label, lw=2.4 if key == "real" else 1.2)
    a.set(title="(b) Phases over 100 steps", xlabel="events later", ylabel="P(same event)", ylim=(0.08, 0.43))
    a.legend(handlelength=1.2)

    a = fig.add_subplot(grid[1, 1])
    for key, c, label in styles:
        h = np.array(structure["check_hazard"][key][:28])
        a.plot(h, color=c, label=label, lw=2.4 if key == "real" else 1.2)
    a.set(title="(c) Maintenance schedule", xlabel="events since the last check", ylabel="P(next is a check)",
          ylim=(0, 0.31))
    save(fig, "fig4_generation")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("data", "all"):
        fig_data()
    if what in ("results", "all"):
        fig_ablations()
        fig_errors()
        fig_generation()
