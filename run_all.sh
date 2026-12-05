#!/usr/bin/env bash
# Reproduces every number, table and figure in the report. Run from the repo root.
set -euo pipefail
rm -f results/experiments.csv   # the experiment log is rebuilt from scratch
python -m eventflow.eda
python -m eventflow.plots eda
python -m eventflow.baselines
python -m eventflow.gbm all
python -m eventflow.run_deep tune gru
python -m eventflow.run_deep tune transformer
python -m eventflow.run_deep ablate
python -m eventflow.run_deep final
python -m eventflow.final
python -m eventflow.generation
python -m eventflow.plots models
