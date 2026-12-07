# Side experiments

Quick checks made while we developed the final pipeline (15 December 2026). They use the same 5,200 / 1,300
split and the same validation score as everything else, and no test data. `run_all.sh` does not repeat them.
The main experiments are in `experiments.csv`.

## Which inputs should the networks get? (GRU, seed 42)

| Inputs besides the event type | Validation log loss |
|---|---|
| sensors + gaps + all five context columns | 1.4354 |
| sensors + gaps + severity + shift | 1.4308 |
| sensors + gaps + severity | 1.4284 |
| **sensors + gaps** (chosen) | **1.4276** |
| severity + gaps + sensors without the missing flags | 1.4280 |
| same, only the 10 sensors that are related to events | 1.4283 |
| same 10 sensors, relative to the system's own running average | 1.4295 |

The Transformer shows the same effect: 1.4295 with all context columns and 1.4226 without them.
Averages of three seeds with all context columns: GRU 1.4269, Transformer 1.4228.

## Position information in the Transformer (dropout 0.1, 20 epochs, all inputs)

| Position | Validation log loss |
|---|---|
| learned vector per position | 1.4924 |
| fixed penalty that grows with distance (ALiBi) | 1.4553 |
| **learned bias per distance and head** (chosen) | **1.4409** |

With dropout 0.1 and 40 epochs it starts to overfit (best 1.4369 at epoch 26, 1.4428 at the end). With
dropout 0.2 it needs 40 epochs (1.4495 after 20).

## Other ideas

| Idea | Result | Decision |
|---|---|---|
| extra task: the network also predicts the next time gap | GRU 1.4360 instead of 1.4354, Transformer 1.4318 instead of 1.4295 | not used |
| GRU batch size 256 (twice as fast) | 1.4306 (learning rate 0.006), 1.4327 (0.004), against 1.4276 | kept 128 |
| GRU batch size 64 | 1.4323 against 1.4328 with 128 (all inputs) | kept 128, it is twice as fast |
| gradient boosting with burst features (length of the current burst, entropy of the last 10 events) | together with the fading counts 1.4719 instead of 1.4812 (60 prefixes per history) | kept only the fading counts |

## Less training data, but trained for longer (GRU, seed 42)

With a quarter of the training histories (1,300) we first trained for 80 epochs, so that the network gets as
many updates as the full model gets in 20 epochs. The validation loss was lowest after 22 epochs (1.4684) and
then rose while the training loss kept falling (validation 1.5214, training 1.3516 at epoch 40, where we
stopped the run). Longer training only overfits, so the data-size ablation in `experiments.csv` uses the same
20 epochs as the full model.
