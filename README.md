# EventFlow: predicting the next event (AI2210 group project)

A system writes a log of events with timestamps and measurements. We read the first part of the log and
predict a probability for each of the 14 events that can come next. The score is multiclass **log loss**
(lower is better).

The report is [`report/EventFlow_report.pdf`](report/EventFlow_report.pdf).

## Team ChickenBombaclat

| Part | Owner | What they did | Main files |
|---|---|---|---|
| **A** | Ramazan Sadir | data loading, validation split, data analysis, first history features, baselines, gradient boosting, figures and result tables; relative positions, short-context ablation and three seeds for the networks; size-matched and long-range generation diagnostics, 100-step rollouts | `data.py`, `eda.py`, `features.py`, `baselines.py`, `gbm.py`, `plots.py`; parts of `deep.py`, `run_deep.py`, `generation.py` |
| **B** | Adi Salimgereyev | GRU and Transformer, tuning and ablations, ensemble and temperature, final test evaluation, error analysis; network inputs without the context columns, tie rule for model choice | `deep.py`, `run_deep.py`, `final.py` |
| **C** | Assanali Aukenov | sequence generator and first generation diagnostics, test-like validation with bootstrap errors, fading-count features and final gradient boosting, leakage tests, final runs, report, README and `run_all.sh`, final clean-up of the code (with an AI assistant, see Section 9 of the report) | `generation.py`, `sequence_stats.py`, `common.py`, `compare.py`, `tests/`, `run_all.sh`, `report/`; parts of `data.py`, `features.py`, `gbm.py` |

## How the code works

Read the files in this order. The first seven are the whole prediction pipeline.

| File in `eventflow/` | What it does |
|---|---|
| `common.py` | log loss, its standard error, the experiment log |
| `data.py` | reads the CSV files, splits the histories 80/20, makes the list of validation predictions |
| `features.py` | turns a history into 264 numbers for the classical models |
| `baselines.py` | uniform, transition table, logistic regression |
| `gbm.py` | gradient boosting on the 264 features |
| `deep.py`, `run_deep.py` | the GRU and the Transformer, and the experiments with them |
| `final.py` | mixes the three best models, scores the test set, error analysis |
| `generation.py`, `sequence_stats.py` | generates new sequences and compares them with real ones |
| `eda.py`, `compare.py`, `plots.py` | data analysis, comparison of models with 95% intervals, figures |

Two ideas are used everywhere:

* A **history** is one system: arrays with one row per event.
* A **cut** is the number of events we have seen. For cut 100 a model gets events 0 to 99 and predicts
  event 100. The validation set has every cut from 90 to 220 of 1,300 histories, the test set has one cut
  for each of its 900 prefixes. So the same functions work for both.

## Setup

Python 3.12 with the versions from `requirements.txt`:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the three data files (download link on the LMS) into `data/`: `eventflow_train.csv`,
`eventflow_test.csv` and `eventflow_test_labels.csv`.

## Reproduce the results

```bash
python -m eventflow.final check   # scores the saved test predictions again (seconds)
python -m pytest tests            # tests, they do not need the data (seconds)
bash run_all.sh                   # all experiments and figures (about 6 hours)
bash run_all.sh final             # only the final models and the test score (about 2 hours)
```

The times are for a laptop with an Apple M4 Max. The networks use the GPU (Apple or CUDA) if there is
one, and the CPU otherwise. If `python` is not the right command on your machine, use
`PYTHON=python3 bash run_all.sh`. Every script can also be started alone, see `run_all.sh`.

All random seeds are fixed. Networks trained on other hardware differ a little: the first GRU scores
1.4267 on a CPU and 1.4276 on the Apple GPU. This is less than the difference between two seeds (about 0.002).

To build the report PDF (needs LaTeX):

```bash
cd report && latexmk -pdf -jobname=EventFlow_report report.tex
```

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

The final mix is 0.6 × Transformer + 0.3 × GRU + 0.1 × gradient boosting. The weights were chosen on
validation only.

The first three rows are the reference baselines of the brief (about 2.64, 1.81 and 1.75 on the test
set). The logistic regression on the current event is the course template notebook, our starting point
(`logreg` in `baselines.py`).

## Where each result comes from

`results/experiments.csv` is the **experiment log** with one row per run.

| In the report | Script | Files in `results/` |
|---|---|---|
| Figure 1, data analysis | `eda.py`, `plots.py` | `eda_summary.txt` |
| Table 1, feature groups | `gbm.py ablate`, `compare.py` | `ablations.csv` |
| Table 3, tuning | `gbm.py tune`, `run_deep.py tune` | `experiments.csv` |
| Table 4, final results | `baselines.py`, `gbm.py final`, `run_deep.py final`, `final.py` | `final_results.csv`, `final_ensemble.json`, `test_predictions.csv`, `model_comparison.csv` |
| Figure 2, what the networks use | `run_deep.py ablate`, `compare.py` | `ablations.csv`, `learning_curves.csv` |
| Figure 3, error analysis | `final.py` | `error_analysis_val.txt`, `per_class_val.csv`, `repeat_vs_switch_val.csv`, `calibration_val.csv` |
| Figure 4 and Table 5, generated sequences | `generation.py` | `generation_diagnostics.csv`, `generation_structure.json` |

`results/side_experiments.md` describes small extra checks made during development. `run_all.sh` does not
repeat them.

## Rules we follow

* The test labels are read by one script only (`final.py`), after all choices are fixed on validation.
* Everything learned from data is fitted on the training part only. For the test predictions the chosen
  models are trained again on all 6,500 training histories.
* No prediction uses information from its future. The tests change the future of a history and check that
  nothing computed for the past changes.
* No pretrained models and no external data.
