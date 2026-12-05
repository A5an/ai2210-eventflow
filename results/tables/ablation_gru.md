| experiment                        |   logloss |   change_vs_full |
|:----------------------------------|----------:|-----------------:|
| FULL MODEL (reference)            |    1.4465 |           0.0000 |
| ablation: no sensors              |    1.4487 |           0.0022 |
| ablation: no time gaps            |    1.4564 |           0.0099 |
| ablation: no context categoricals |    1.4473 |           0.0008 |
| ablation: events only             |    1.4616 |           0.0151 |
| ablation: last 5 events only      |    1.6121 |           0.1656 |
| ablation: last 20 events only     |    1.5532 |           0.1067 |
| ablation: last 60 events only     |    1.5830 |           0.1365 |
| best config seed=1                |    1.4443 |          -0.0022 |
| best config seed=2                |    1.4467 |           0.0002 |
