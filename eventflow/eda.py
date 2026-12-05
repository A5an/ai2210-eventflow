"""Part A - exploratory data analysis. Prints and saves the key numbers.

Run:  python -m eventflow.eda
Outputs: results/eda_summary.txt (figures: eventflow/plots.py)
"""
import pandas as pd

from .common import NUM_COLS, RESULTS_DIR
from .data import load_raw


def main():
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

    # Figures are made by eventflow/plots.py (python -m eventflow.plots eda)


if __name__ == "__main__":
    main()
