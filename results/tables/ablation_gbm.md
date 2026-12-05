| experiment                         |   logloss |   change_vs_full |
|:-----------------------------------|----------:|-----------------:|
| FULL MODEL (reference)             |    1.5154 |           0.0000 |
| ablation: without lags             |    1.5176 |           0.0022 |
| ablation: without counts           |    1.5306 |           0.0152 |
| ablation: without recency          |    1.5754 |           0.0600 |
| ablation: without gaps             |    1.5184 |           0.0030 |
| ablation: without sensors          |    1.5205 |           0.0051 |
| ablation: without context          |    1.5209 |           0.0055 |
| ablation: only lags                |    1.6090 |           0.0936 |
| ablation: only lags+counts+recency |    1.5179 |           0.0025 |
| training prefixes per sequence=5   |    1.5601 |           0.0447 |
| training prefixes per sequence=40  |    1.5091 |          -0.0063 |
