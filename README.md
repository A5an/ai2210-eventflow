# EventFlow: predicting the next event (AI2210 group project)

Given the history of a system (a list of timestamped events with measurements), we predict
a probability for each of the 14 possible next events. The score is multiclass **Log Loss**
(lower is better).

## Team ChickenBombaclat and work split

The project is split into three parts.

| Part | Owner | What it contains | Code |
|---|---|---|---|
| **A** | Ramazan Sadir | data loading, validation split, EDA, feature engineering, baselines, classical model (gradient boosting), its tuning and feature ablations | `eventflow/common.py`, `data.py`, `features.py`, `eda.py`, `baselines.py`, `gbm.py` |
| **B** | Adi Salimgereyev | deep models (GRU, Transformer), their tuning and ablations, ensemble, final test evaluation, error analysis | `eventflow/deep.py`, `run_deep.py`, `final.py` |
| **C** | Assanali Aukenov | generative sequence analysis (rollouts + diagnostics), reproducibility (run script, README), written report | `eventflow/generation.py`, `run_all.sh`, `report/` |

## Setup

```bash
pip install -r requirements.txt
```

Put the three data files from the LMS into `data/`:

```
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

## Reproduce everything

```bash
bash run_all.sh
```

This runs, in order (all from the repo root):

```bash
python -m eventflow.eda                        # A: data statistics + figures
python -m eventflow.baselines                  # A: uniform / transition table / logistic regression
python -m eventflow.gbm all                    # A: GBM tuning, feature ablations, final GBM
python -m eventflow.run_deep tune gru          # B: GRU tuning
python -m eventflow.run_deep tune transformer  # B: Transformer tuning
python -m eventflow.run_deep ablate            # B: GRU ablations (sensors, gaps, context length, ...)
python -m eventflow.run_deep final             # B: retrain best deep models, save probabilities
python -m eventflow.final                      # B: ensemble, single test evaluation, error analysis
python -m eventflow.generation                 # C: rollouts + generation diagnostics
```

The whole run takes a few hours on a laptop (Apple M-series GPU via PyTorch MPS; CPU also works).
All random seeds are fixed (`SEED = 42` in `eventflow/common.py`). Small differences in the
last digit can appear between machines because GPU arithmetic is not bit-exact.

## Where the results are

| File | Content |
|---|---|
| `results/experiments.csv` | **experiment log**: every run, with part, model, setting, split and log loss |
| `results/final_results.csv` | final validation and test scores of all models |
| `results/final_ensemble.json` | ensemble weights and temperature (chosen on validation) |
| `results/error_analysis_*.txt` | error analysis of the final model |
| `results/generation_diagnostics.csv`, `generation_examples.txt` | generative analysis |
| `results/figures/` | all figures used in the report |
| `report/report.md` | the written report |

## Rules we follow

* The test labels are used only once, for the final evaluation. All choices are made on the
  local validation split (20% of training sequences, cut like the test prefixes).
* Everything learned from data (scalers, vocabularies, models) is fitted on the training part only.
* No pretrained models or external data.
