"""Part A - exploratory data analysis. Prints key numbers and saves figures.

Run:  python -m eventflow.eda
Outputs: results/eda_summary.txt, results/figures/eda_*.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import FIG_DIR, NUM_COLS, RESULTS_DIR
from .data import EVENTS, load_raw


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tr, te, lab = load_raw()
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    say(f"train rows {len(tr)}, sequences {tr.sequence_id.nunique()}")
    say(f"test rows {len(te)}, sequences {te.sequence_id.nunique()}")
    Ltr = tr.groupby("sequence_id").size()
    Lte = te.groupby("sequence_id").size()
    say(f"train length min/median/max: {Ltr.min()}/{int(Ltr.median())}/{Ltr.max()}")
    say(f"test prefix length min/median/max: {Lte.min()}/{int(Lte.median())}/{Lte.max()}")

    say("\nEvent frequencies (train rows) vs test next-event labels:")
    f_tr = tr.event_type.value_counts(normalize=True)
    f_te = lab.next_event.value_counts(normalize=True)
    for e in f_tr.index:
        say(f"  {e:<20} {f_tr[e]:.3f}   {f_te.get(e, 0):.3f}")

    say("\nSubsystem is fully determined by event type (one subsystem per event):")
    say(f"  max distinct subsystems per event type = {tr.groupby('event_type').subsystem.nunique().max()}")

    say("\nMissing values (fraction of rows):")
    miss = tr[NUM_COLS].isna().mean()
    say(f"  sensors: {miss.min():.3f} .. {miss.max():.3f}; categorical/timestamps: 0")

    say("\nCorrelation of redundant sensor pairs:")
    for a, b in [("temperature_reading", "temp_probe_b"), ("vibration_reading", "vibration_probe_b")]:
        say(f"  {a} vs {b}: r = {tr[a].corr(tr[b]):.3f}")

    gap = tr.groupby("sequence_id").timestamp.diff().dropna()
    say(f"\nTime gaps: mean {gap.mean():.3f}, median {gap.median():.3f}, max {gap.max():.2f}")

    # How predictable is the next event from the previous one?
    nxt = tr.groupby("sequence_id").event_type.shift(-1)
    ct = pd.crosstab(tr.event_type, nxt, normalize="index")
    say("\nMost likely next event given the previous event:")
    for e in ct.index:
        say(f"  {e:<20} -> {ct.loc[e].idxmax():<20} p={ct.loc[e].max():.2f}")

    # Does the event mix drift over the history?
    tr["pos_bin"] = pd.cut(tr.event_index, [0, 50, 100, 150, 200, 250], include_lowest=True)
    drift = pd.crosstab(tr.pos_bin, tr.event_type, normalize="index")
    say("\nShare of RECOVERY / MAINTENANCE_CHECK by position in history:")
    for b in drift.index:
        say(f"  {str(b):<14} RECOVERY {drift.loc[b, 'RECOVERY']:.3f}  MAINT {drift.loc[b, 'MAINTENANCE_CHECK']:.3f}")

    (RESULTS_DIR / "eda_summary.txt").write_text("\n".join(lines) + "\n")

    # Figure 1: overview
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    f_tr.sort_values().plot.barh(ax=ax[0, 0], color="#4C72B0")
    ax[0, 0].set_title("Event frequency (train rows)")
    ax[0, 1].hist(Ltr, bins=30, alpha=0.7, label="train full length")
    ax[0, 1].hist(Lte, bins=30, alpha=0.7, label="test prefix length")
    ax[0, 1].legend(); ax[0, 1].set_title("Sequence lengths")
    ax[1, 0].hist(gap, bins=60, color="#55A868")
    ax[1, 0].set_title("Time gap between consecutive events"); ax[1, 0].set_yscale("log")
    im = ax[1, 1].imshow(ct.reindex(index=EVENTS, columns=EVENTS).fillna(0), cmap="Blues")
    ax[1, 1].set_xticks(range(14)); ax[1, 1].set_xticklabels([e[:8] for e in EVENTS], rotation=90, fontsize=7)
    ax[1, 1].set_yticks(range(14)); ax[1, 1].set_yticklabels([e[:8] for e in EVENTS], fontsize=7)
    ax[1, 1].set_title("P(next | previous)"); fig.colorbar(im, ax=ax[1, 1])
    fig.tight_layout(); fig.savefig(FIG_DIR / "eda_overview.png", dpi=120); plt.close(fig)

    # Figure 2: average sensor value per event type
    prof = tr.groupby("event_type")[NUM_COLS].mean()
    prof = (prof - prof.mean()) / (prof.std() + 1e-9)
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(prof.values, cmap="RdBu_r", aspect="auto", vmin=-2.5, vmax=2.5)
    ax.set_yticks(range(len(prof))); ax.set_yticklabels(prof.index, fontsize=8)
    ax.set_xticks(range(len(NUM_COLS))); ax.set_xticklabels(NUM_COLS, rotation=60, ha="right", fontsize=8)
    ax.set_title("Mean sensor value per event type (z-scored across event types)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(FIG_DIR / "eda_sensors.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
