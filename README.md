# EventFlow: Temporal Event Prediction (AI2210 Group Project)

Predicting the next event in timestamped operational histories of simulated systems.
Evaluated with multiclass **Log Loss** on 14 event classes.

## Data

Download the EventFlow dataset from the LMS link in the project brief and place the
files in `data/`:

- `data/eventflow_train.csv` — complete histories for 6,500 training systems
- `data/eventflow_test.csv` — observed prefixes for 900 test systems
- `data/eventflow_test_labels.csv` — true next-event labels (final evaluation only, never used for training/tuning)

## Environment

```bash
conda activate ai2210          # Python 3.12, torch 2.14, sklearn, pandas
# or: pip install -r requirements.txt
```

Note: the conda env originally shipped two conflicting OpenMP runtimes (pip torch's
bundled `libomp.dylib` + conda `llvm-openmp`), causing segfaults. Fix applied:
`torch/lib/libomp.dylib` was replaced with a symlink to the env's `lib/libomp.dylib`.

## Reproducing the results

All entry points are scripts under `src/` (run from the repo root with the data in
`data/`). Every experiment appends to `experiments/results.csv` — the experiment
log used in the report.

```bash
python -m src.eda                     # EDA stats + figures -> report/figures/
python -m src.baselines               # uniform / transition table / logistic regression
python -m src.gbm                     # classical GBM on window features (val)
python -m src.run_deep lstm           # LSTM (val)
python -m src.run_deep transformer    # causal Transformer (val)
python -m src.ablations gbm           # GBM feature-group / window ablations
python -m src.ablations lstm          # LSTM input-group / context ablations
python -m src.run_generation          # rollout analysis + diagnostics + figure
python -m src.final lstm 12           # full-train retrain + single test evaluation
python -m src.error_analysis ensemble test   # error analysis figures
```

The ensemble evaluation (final system) is in the git history under the commit
"Final test evals" and combines `outputs/final_lstm_test_proba.npy` with a
full-train GBM; `outputs/test_predictions.csv` holds the final per-class
probabilities for the 900 test sequences.

## Layout

```
data/            dataset CSVs (not committed)
src/             data loading, features, models, training, evaluation, generation
experiments/     results.csv experiment log
outputs/         trained weights, predictions, generated continuations (not committed)
report/          report source (report.md) and figures
```

## Validation protocol

Split by `sequence_id` (whole systems) so no history leaks across train/validation.
All preprocessing that learns from data (encoders, scalers, imputation) is fitted on
the training portion only. Test labels are used exactly once, for the final reported score.
