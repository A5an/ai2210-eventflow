#!/usr/bin/env bash
# Repeats the experiments of the report. Run it from the folder of this file.
#
#   bash run_all.sh          everything, about 6 hours
#   bash run_all.sh final    only the final models, the test score and the generated sequences, about 2 hours
set -euo pipefail
run() { echo "[$(date +%H:%M)] $*"; "${PYTHON:-python}" -m "$@"; }

if [ "${1:-all}" = "all" ]; then
  rm -f results/experiments.csv results/learning_curves.csv     # start new logs
  run eventflow.eda                # data analysis
  run eventflow.gbm tune           # gradient boosting
  run eventflow.gbm ablate
  run eventflow.run_deep tune      # GRU and Transformer
  run eventflow.run_deep ablate
fi

run eventflow.baselines            # simple models
run eventflow.gbm final
run eventflow.run_deep final
run eventflow.final                # final mix, test score, error analysis
run eventflow.generation           # generated sequences

if [ "${1:-all}" = "all" ]; then
  run eventflow.compare            # which differences are real?
  run eventflow.plots              # figures
fi
