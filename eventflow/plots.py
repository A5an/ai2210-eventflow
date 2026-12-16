"""The four figures of the report, saved in results/figures/ as .pdf and .png.

Run:  python -m eventflow.plots     # after all other scripts, it only reads their results
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import OUTPUT_DIR, RESULTS_DIR
from .data import EVENTS, N_CLASSES, NUM_COLS, load_data
from .sequence_stats import chance_after

BLUE, ORANGE, GREEN, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
BLACK, GRAY, LIGHT = "#191919", "#666666", "#dcdcdc"
MODEL_COLOR = {"gru": BLUE, "transformer": ORANGE}
DASHED = dict(color=GRAY, lw=0.9, ls=(0, (4, 3)))
DOT = dict(marker="o", ms=4.2, mec="white", mew=0.6)
WIDTH = 6.6     # text width of the report in inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 7,
    "axes.labelcolor": GRAY, "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.6, "text.color": BLACK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.5, "xtick.color": GRAY, "ytick.color": GRAY,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 6.5, "legend.handlelength": 1.2, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def nice(event):
    return event.replace("_", " ").capitalize()


def save(fig, name):
    folder = RESULTS_DIR / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=220)
    print("saved", name)


# ------------------------------------------------------------------ Figure 1: the data

def repeat_lift(histories, event, lags):
    """How much more likely than usual is an event, `lag` steps after it happened?"""
    usual = np.mean(np.concatenate([h.events for h in histories]) == event)
    later = []
    for lag in lags:
        now = np.concatenate([h.events[:-lag] for h in histories]) == event
        then = np.concatenate([h.events[lag:] for h in histories]) == event
        later.append(then[now].mean() / usual)
    return later


def variance_explained(values, groups):
    """Share of the variance of a sensor that is explained by the averages of the groups."""
    ok = ~np.isnan(values)
    values, groups = values[ok].astype(float), groups[ok]
    means = np.bincount(groups, values) / np.maximum(np.bincount(groups), 1)
    return means[groups].var() / values.var()


def figure_data(d):
    events = np.concatenate([h.events for h in d.train])
    share = np.bincount(events) / len(events)
    phases = (("COOLING_FAULT", RED), ("VIBRATION_WARNING", BLUE), ("RECOVERY", GREEN))
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0), layout="constrained")
    a, b, c, e, f, g = axes.ravel()

    order = np.argsort(share)
    a.barh([nice(EVENTS[i]) for i in order], share[order], height=0.65, color=BLUE)
    for y in (0, N_CLASSES - 1):
        a.text(share[order[y]] + 0.005, y, f"{share[order[y]]:.0%}", va="center", fontsize=6.5)
    a.set(title="(a) Classes are unbalanced", xlabel="share of training events", xlim=(0, 0.31))
    a.xaxis.set_major_formatter("{x:.0%}")
    a.tick_params(axis="y", labelsize=5.6)
    a.grid(axis="y", visible=False)

    bins = np.linspace(90, 221, 14)
    train, test = np.array([len(h) for h in d.full]), np.array([len(h) for h in d.test.histories])
    rng = np.random.default_rng(0)
    random_cut = [rng.integers(90, min(220, n - 1) + 1) for n in train]
    b.hist(test, bins, weights=np.full(len(test), 1 / len(test)), color=LIGHT, rwidth=0.88, label="test prefixes")
    for x, color, label in ((train - 30, BLUE, "training length minus 30"),
                            (random_cut, ORANGE, "one random cut per history")):
        b.plot((bins[:-1] + bins[1:]) / 2, np.histogram(x, bins)[0] / len(x), color=color, label=label)
    b.set(title="(b) What test prefixes look like", xlabel="observed events", ylabel="share", ylim=(0, 0.215))
    b.legend(loc="upper right")
    b.grid(axis="x", visible=False)

    lags = range(1, 81)
    for event, color in phases:
        c.plot(lags, repeat_lift(d.train, EVENTS.index(event), lags), color=color, label=nice(event))
    c.axhline(1, **DASHED)
    c.text(80, 0.72, "usual rate", ha="right", color=GRAY, fontsize=6)
    c.set(title="(c) Events come in phases", xlabel="events later", ylabel="same event, times usual rate")
    c.set_ylim(bottom=0)
    c.legend()

    check = EVENTS.index("MAINTENANCE_CHECK")
    e.plot(chance_after([h.events for h in d.train], check, 33), color=BLUE)
    e.axhline(share[check], **DASHED)
    e.text(32, share[check] + 0.004, "usual rate", ha="right", color=GRAY, fontsize=6)
    e.set(title="(d) Checks are scheduled", xlabel="events since the last maintenance check",
          ylabel="P(next is a check)", ylim=(0, 0.26))

    nums = np.concatenate([h.nums for h in d.train])
    system = np.repeat(np.arange(len(d.train)), [len(h) for h in d.train])
    by_system = np.array([variance_explained(x, system) for x in nums.T])
    by_event = np.array([variance_explained(x, events) for x in nums.T])
    order, y = np.argsort(by_system), np.arange(len(NUM_COLS))
    f.hlines(y, by_event[order], by_system[order], color=LIGHT, lw=2.2)
    f.plot(by_event[order], y, "o", ms=3.6, color=ORANGE, label="event type")
    f.plot(by_system[order], y, "o", ms=3.6, color=BLUE, label="which system it is")
    names = [NUM_COLS[j].replace("_reading", "").replace("_ch_", " ").replace("_", " ") for j in order]
    f.set_yticks(y, names, fontsize=5.4)
    f.set(title="(e) Sensors describe the system", xlabel="share of sensor variance explained", xlim=(-0.02, 0.56))
    f.legend(loc="lower right", handletextpad=0.2)
    f.grid(axis="y", visible=False)

    position = np.concatenate([np.arange(len(h)) for h in d.train]) // 10
    for event, color in phases[::-1]:
        rate = np.bincount(position, events == EVENTS.index(event)) / np.bincount(position)
        g.plot(np.arange(len(rate)) * 10 + 5, rate, color=color, label=nice(event))
    g.axvspan(90, 220, color=LIGHT, alpha=0.35, lw=0)
    g.text(155, 0.005, "test cuts", ha="center", color=GRAY, fontsize=6)
    g.set(title="(f) Histories start alike", xlabel="position in the history", ylabel="share of events",
          ylim=(0, 0.48))
    g.legend(loc="upper center")
    save(fig, "fig1_data")


# ------------------------------------------------------------------ Figure 2: ablations

def figure_ablations():
    table = pd.read_csv(RESULTS_DIR / "ablations.csv")
    gru = table[table.model == "gru"].set_index("experiment")
    transformer = table[table.model == "transformer"].set_index("experiment")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.15), layout="constrained", width_ratios=[1.15, 1, 1])

    shown = [("GRU", gru, BLUE, name) for name in ("with recency inputs", "with context columns", "no time gaps",
                                                   "no sensors", "event types only")]
    shown += [("Transformer", transformer, ORANGE, name) for name in ("with context columns", "absolute positions")]
    for y, (model, rows, color, name) in enumerate(shown):
        row = rows.loc[name]
        a.hlines(y, row.ci_low, row.ci_high, color=color, lw=1.6)
        a.plot(row.change, y, color=color, **DOT)
        a.text(row.ci_high + 0.0012, y, f"{row.change:+.3f}".replace("-", "−"), va="center", fontsize=6)
    a.axvline(0, **DASHED)
    a.set_yticks(range(len(shown)), [f"{model}: {name}" for model, _, _, name in shown], fontsize=6.2)
    a.invert_yaxis()
    a.set(title="(a) One change at a time", xlabel="change in log loss (right = worse)",
          xlim=(-0.006, transformer.ci_high.max() + 0.014))
    a.grid(axis="y", visible=False)

    ks = [1, 2, 5, 10, 20, 40, 80]
    rows = gru.loc[[f"last {k} events only" for k in ks]]
    full = (rows.logloss - rows.change).mean()
    b.axhline(full, **DASHED)
    b.text(1, full - 0.008, f"full history: {full:.3f}", color=GRAY, fontsize=6, va="top")
    b.errorbar(ks, rows.logloss, yerr=[rows.change - rows.ci_low, rows.ci_high - rows.change], color=BLUE,
               elinewidth=1.2, **DOT)
    for k, loss in zip(ks, rows.logloss):
        b.text(k * 1.1, loss + 0.008, f"{loss:.2f}", fontsize=6)
    b.set_xscale("log")
    b.set_xticks(ks, ks)
    b.minorticks_off()
    b.set(title="(b) How much history is needed?", xlabel="events the GRU may see", ylabel="validation log loss",
          ylim=(full - 0.045, rows.logloss.max() + 0.04), xlim=(0.85, 120))

    curves = pd.read_csv(RESULTS_DIR / "learning_curves.csv")
    curves = curves[curves.experiment.str.startswith("final")].groupby(["model", "epoch"])[["train", "val"]].mean()
    for model, name in (("gru", "GRU"), ("transformer", "Transformer")):
        curve = curves.loc[model]
        c.plot(curve.val, color=MODEL_COLOR[model], label=f"{name}, validation")
        c.plot(curve.train, color=MODEL_COLOR[model], lw=1, ls=(0, (1.5, 1.5)), label=f"{name}, training")
    c.set(title="(c) Learning curves", xlabel="epoch", ylabel="log loss", ylim=(1.40, 1.62))
    c.legend(handlelength=1.6)
    save(fig, "fig2_ablations")


# ------------------------------------------------------------------ Figure 3: error analysis

def figure_errors():
    by_event = pd.read_csv(RESULTS_DIR / "per_class_val.csv").sort_values("logloss", ascending=False)
    calibration = pd.read_csv(RESULTS_DIR / "calibration_val.csv")
    repeat = pd.read_csv(RESULTS_DIR / "repeat_vs_switch_val.csv")       # row 0 = same event, row 1 = another one
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.3), layout="constrained", width_ratios=[1.35, 1, 1])

    a.barh([nice(e) for e in by_event.true], by_event.logloss, height=0.62, color=BLUE)
    for y, (loss, share) in enumerate(zip(by_event.logloss, by_event.share_of_loss)):
        a.text(loss + 0.06, y, f"{share:.0%}", va="center", fontsize=5.8, color=GRAY)
    a.tick_params(axis="y", labelsize=6)
    a.set(title="(a) Loss by true event", xlabel="log loss (label: share of the total loss)", xlim=(0, 5.2))
    a.grid(axis="y", visible=False)

    b.plot([0, 1], [0, 1], **DASHED)
    b.plot(calibration.predicted, calibration.observed, color=BLUE, **DOT)
    b.set(title="(b) Calibration", xlabel="predicted probability", ylabel="how often it happened",
          xlim=(0, 1), ylim=(0, 1))

    for shift, values, color, label in ((-0.19, repeat.share, LIGHT, "share of predictions"),
                                        (0.19, repeat.share_of_loss, BLUE, "share of the loss")):
        c.bar(np.arange(2) + shift, values, 0.34, color=color, label=label)
        for x, value in enumerate(values):
            c.text(x + shift, value + 0.02, f"{value:.0%}", ha="center", fontsize=6)
    c.set_xticks([0, 1], ["burst goes on", "event changes"])
    c.set_yticks(np.arange(0, 1.01, 0.25))
    c.yaxis.set_major_formatter("{x:.0%}")
    c.set(title="(c) Changes are the hard part", ylim=(0, 1.28))
    c.legend(loc="upper left", handlelength=1)
    c.grid(axis="x", visible=False)
    save(fig, "fig3_errors")


# ------------------------------------------------------------------ Figure 4: generated sequences

CODES = dict(zip(EVENTS, "CR CA CO CF ES LD LI MC PW RE RC SR TW VW".split()))
EVENT_COLOR = {"COOLING_FAULT": (RED, "white"), "RECOVERY": (GREEN, "white"), "TEMP_WARNING": (YELLOW, BLACK),
               "VIBRATION_WARNING": (BLUE, "white"), "MAINTENANCE_CHECK": (GRAY, "white")}


def draw_events(ax, y, x, events):
    for j, event in enumerate(events):
        fill, text = EVENT_COLOR.get(EVENTS[event], ("#e9e9e9", BLACK))
        ax.add_patch(plt.Rectangle((x + j + 0.04, y - 0.42), 0.92, 0.84, color=fill, lw=0))
        ax.text(x + j + 0.5, y, CODES[EVENTS[event]], ha="center", va="center", fontsize=4.6, color=text)


def figure_generation(d):
    samples = np.load(OUTPUT_DIR / "generated.npz")
    structure = json.loads((RESULTS_DIR / "generation_structure.json").read_text())
    fig = plt.figure(figsize=(WIDTH, 2.95), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[2.45, 1])

    a = fig.add_subplot(grid[:, 0])
    prefixes = [h.events[:-30] for h in d.val.histories]
    last = [EVENTS[p[-1]] for p in prefixes]
    y, ticks = 0, {}
    for event in ("RECOVERY", "COOLING_FAULT", "VIBRATION_WARNING"):
        i = last.index(event)                    # the first history that ends with this event, no cherry-picking
        for name, events in (("real", samples["real"][i]), ("sample 1", samples["gru"][i, 0]),
                             ("sample 2", samples["gru"][i, 1]), ("sample 3", samples["gru"][i, 2])):
            draw_events(a, y, 0, prefixes[i][-10:])
            draw_events(a, y, 10.6, events)
            ticks[y] = name
            y -= 1
        y -= 0.5
    a.text(0, 0.62, "end of the prefix", fontsize=6, color=GRAY)
    a.text(10.6, 0.62, "next 30 events", fontsize=6, color=GRAY)
    a.set(xlim=(0, 40.6), ylim=(y + 0.9, 1.1), xticks=[],
          title="(a) Real and generated continuations of three held-out histories")
    a.set_yticks(list(ticks), ticks.values(), fontsize=6)
    a.grid(False)
    a.spines[["left", "bottom"]].set_visible(False)

    b, c = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    for name, color, label in (("markov", ORANGE, "Markov chain"), ("real", BLACK, "real"), ("gru", BLUE, "GRU")):
        style = dict(color=color, label=label, lw=2.4 if name == "real" else 1.2)
        b.plot(range(1, 71), structure["long"][name]["same_event_again"], **style)
        c.plot(structure["schedule"][name], **style)
    b.set(title="(b) Phases over 100 steps", xlabel="events later", ylabel="P(same event)", ylim=(0.08, 0.43))
    b.legend()
    c.set(title="(c) Maintenance schedule", xlabel="events since the last check", ylabel="P(next is a check)",
          ylim=(0, 0.31))
    save(fig, "fig4_generation")


if __name__ == "__main__":
    d = load_data()
    figure_data(d)
    figure_ablations()
    figure_errors()
    figure_generation(d)
