#!/usr/bin/env bash
# Rebuilds the results of the report from the three data files. Run from the repo root.
#
#   bash run_all.sh          every number, table and figure
#   bash run_all.sh final    only the final models, the test evaluation and the generated sequences
#                            (uses the settings already chosen in results/*_best_*.json)
set -euo pipefail
mode=${1:-all}
py="${PYTHON:-python}"
echo "Log of started steps:"
step() { echo "[$(date +%H:%M)] $*"; "$py" -m "$@"; }

if [ "$mode" = "all" ]; then
  rm -f results/experiments.csv              # the experiment log is rebuilt from scratch
  rm -rf results/curves outputs/val_nll
  step eventflow.eda                         # A: data statistics
  step eventflow.plots data                  # A: Figure 1
  step eventflow.baselines                   # A: uniform, transition table, logistic regression
  step eventflow.gbm all                     # A: tuning, feature ablations, final model
  step eventflow.run_deep tune               # B: hyper-parameters of GRU and Transformer
  step eventflow.run_deep ablate             # B: ablations
  step eventflow.run_deep final              # B: 3 seeds each, refit on all training histories
  step eventflow.final                       # B: final mix, test evaluation, error analysis
  step eventflow.generation                  # C: rollouts and diagnostics
  step eventflow.tables                      # C: tables and numbers of the report
  step eventflow.plots results               # C: Figures 2-4
elif [ "$mode" = "final" ]; then
  step eventflow.baselines
  step eventflow.gbm final
  step eventflow.run_deep final
  step eventflow.final
  step eventflow.generation
else
  echo "usage: bash run_all.sh [all|final]"; exit 1
fi
echo "[$(date +%H:%M)] done"
