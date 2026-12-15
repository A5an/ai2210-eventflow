# EventFlow: predicting the next event (AI2210 group project)

Given the history of a system (a list of timestamped events with measurements), we predict a
probability for each of the 14 possible next events. The score is multiclass **log loss** (lower is
better).

The written report is [`report/EventFlow_report.pdf`](report/EventFlow_report.pdf).

## Team ChickenBombaclat

| Part | Owner | What it contains | Code |
|---|---|---|---|
| **A** | Ramazan Sadir | data loading, validation split, EDA, features, baselines, gradient boosting with its tuning and ablations | `common.py`, `data.py`, `features.py`, `evaluate.py`, `eda.py`, `baselines.py`, `gbm.py` |
| **B** | Adi Salimgereyev | GRU and Transformer, their tuning and ablations, final mix, test evaluation, error analysis | `deep.py`, `run_deep.py`, `final.py` |
| **C** | Assanali Aukenov | sequence generation study, figures and tables, reproducibility, report | `generation.py`, `plots.py`, `tables.py`, `run_all.sh`, `report/` |

## Setup

Python 3.12. The versions in `requirements.txt` are the ones used for the reported results.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the three data files from the LMS into `data/`:

```
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

## Reproduce the results

```bash
bash run_all.sh            # every number, table and figure of the report
bash run_all.sh final      # only the final models, the test evaluation and the generated sequences
python -m eventflow.final check   # re-scores the committed test predictions (seconds)
python -m pytest tests            # checks for leakage and for the diagnostics (seconds)
```

`run_all.sh` takes about 6 hours on a laptop with an Apple M4 Max (networks on the GPU through PyTorch
MPS, gradient boosting on the CPU). `run_all.sh final` takes about 2 hours, one of them for the final
gradient boosting on all 1 million training prefixes. It uses the settings that the tuning already chose
(`results/*_best_*.json`). A CUDA GPU or a CPU also works. If `python` is not the right command on your
machine, use `PYTHON=python3 bash run_all.sh`.

Every script can also be started alone, in the order listed in `run_all.sh`, for example
`python -m eventflow.generation`.

All random seeds are fixed. On the machine above a second run gives exactly the same numbers. On other
hardware the training of the networks is not bit-exact: the first GRU seed trained on the CPU scores
1.4267 on validation instead of 1.4276 on the Apple GPU. Such differences are smaller than the
differences between two seeds (about 0.002).

## Results

| Model | Validation | Test (± standard error) | Test accuracy |
|---|---|---|---|
| Uniform, 1/14 for every event | 2.639 | 2.639 ± 0.000 | 5.6% |
| Transition table (previous event) | 1.768 | 1.807 ± 0.040 | 43.2% |
| Logistic regression, current event only | 1.723 | 1.752 ± 0.040 | 46.1% |
| Logistic regression, 264 history features | 1.542 | 1.556 ± 0.043 | 52.8% |
| Gradient boosting | 1.455 | 1.472 ± 0.044 | 55.9% |
| GRU, average of 3 seeds | 1.422 | 1.460 ± 0.045 | 55.7% |
| Transformer, average of 3 seeds | 1.416 | 1.439 ± 0.046 | 56.3% |
| **Final mix** | **1.411** | **1.437 ± 0.045** | 56.1% |

Multiclass log loss, lower is better. The final mix is 0.6 × Transformer + 0.3 × GRU + 0.1 × gradient boosting
(temperature 1), chosen on validation only. Validation = 1,300 held-out training histories, each scored
at every cut from 90 to 220 events (120,478 predictions). Test = the 900 provided test prefixes, scored once.

## Where to find things

| File | Content |
|---|---|
| `results/experiments.csv` | **experiment log**: one row per run with part, model, setting, split, log loss and standard error |
| `results/final_results.csv` | validation and test scores of all models |
| `results/test_predictions.csv` | final probabilities for the 900 test histories |
| `results/final_ensemble.json` | weights and temperature of the final mix (chosen on validation) |
| `results/*_best_*.json` | settings chosen by the tuning |
| `results/ablations.csv` | every ablation against its reference, with 95% intervals |
| `results/error_analysis_val.txt`, `..._test.txt` | error analysis of the final model |
| `results/generation_diagnostics.csv`, `generation_examples.txt` | generated sequences against real ones |
| `results/figures/` | the figures of the report (`.pdf` and `.png`) |
| `results/curves/` | learning curve of every network |
| `results/side_experiments.md` | small extra checks made during development (not repeated by `run_all.sh`) |
| `report/` | LaTeX source of the report. `numbers.tex` and `tables/` are written by `eventflow/tables.py` |

## Rules we follow

* The test labels are read by one script only (`eventflow/final.py`), after all choices are fixed on
  the local validation set.
* The local validation set is 20% of the training histories. Every history is scored at all cuts from
  90 to 220 events, weighted so that each prefix length counts the same, as in the test set.
* Everything learned from data (vocabularies, scalers, models) is fitted on the training part only. For
  the test predictions the chosen models are refitted on all 6,500 training histories.
* No prediction uses information from its future. `python -m pytest tests` checks this for the features
  and for the networks, together with the short-context training batches and the generation diagnostics.
  The tests use small random histories, so they run in seconds and do not need the data.
* No pretrained models and no external data.
