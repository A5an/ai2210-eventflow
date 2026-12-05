# EventFlow: Predicting the Next Event

**AI2210 – Deep Learning & Neural Networks – Group Project**

**Team:** ChickenBombaclat
**Students:** Ramazan Sadir, Adi Salimgereyev, Assanali Aukenov

| Part | Student | What they did |
|---|---|---|
| A | Ramazan Sadir | data exploration, validation split, features, baselines, gradient boosting |
| B | Adi Salimgereyev | GRU and Transformer, tuning, ablations, ensemble, test evaluation, error analysis |
| C | Assanali Aukenov | sequence generation study, figures, reproducibility, this report |

Every number in this report comes from `results/experiments.csv`, `results/tables/` and
`results/figures/`. All of them are rebuilt by `bash run_all.sh`.

---

## 0. Summary in five sentences

1. The task: look at the history of a machine and give a probability for each of the 14 possible next events.
2. The score is log loss. Lower is better. Guessing 1/14 for every class gives 2.64.
3. Our best model is a GRU (a recurrent neural network), mixed 90/10 with a gradient-boosting model.
   It gets **1.444 on validation and 1.465 on the test set**. The simple baselines get 1.81 and 1.75.
4. The most useful information is **"how long ago did each event last happen"**. Sensors,
   time gaps and context columns help only a little.
5. A GRU that generates new sequences gets the event counts, the short-range order and the timing
   about right, does not copy training data, but only weakly follows the specific history it starts from.

---

## 1. The data

### 1.1 What is in the files

* Training: 6,500 full histories, 1,203,963 rows. Each history has 120–250 events.
* Test: 900 histories, cut just before the event we must predict. They have 90–220 observed events.
* Each row has: time stamp, event type (14 types), subsystem, severity, four context columns
  (shift, operator group, device family, firmware), and 16 sensor readings.

### 1.2 What we learned from looking at the data

**The classes are very unbalanced (Fig. 1).** `RECOVERY` is 27% of all events and 31% of the test
labels. The four rarest events are each under 2%. This matters for log loss: if a rare event
happens and we gave it a tiny probability, we pay a very large penalty.

![Fig 1](../results/figures/eda_1_class_balance.png)

**Test histories are shorter than training histories (Fig. 2).** Training histories are complete
(median 185 events). Test histories are cut somewhere between 90 and 220 events. Our validation
split copies this (Section 2).

![Fig 2](../results/figures/eda_2_lengths.png)

**The previous event says a lot about the next one (Fig. 3).** After `RECOVERY`, the next event is
`RECOVERY` again 73% of the time. After `COOLING_FAULT`, it is `COOLING_FAULT` 57% of the time.
Events come in bursts. This is why the "previous event" baseline already gets 1.81.

![Fig 3](../results/figures/eda_3_transition_matrix.png)

**The start of a history is different (Fig. 4).** In the first ~50 events there is less `RECOVERY`
and more cooling events. After that the mix is stable. Because test prefixes start at 90 events,
we do not train the GBM on very short prefixes (we use prefixes of at least 30 events).

![Fig 4](../results/figures/eda_4_event_mix_by_position.png)

**Sensors differ between event types, but not by much (Fig. 5).** For example, temperature is high
at `TEMP_WARNING` and vibration is high at `VIBRATION_WARNING`. So sensors carry some signal, but
most of this signal is already contained in the event type itself.

![Fig 5](../results/figures/eda_5_sensor_profile_per_event.png)

**Recency is the strongest signal (Fig. 6).** If an event happened 1 step ago, it is very likely to
happen again. The probability then falls quickly. `MAINTENANCE_CHECK` is the opposite: the longer
since the last check, the *more* likely a check becomes. This looks like a schedule. This plot is
the reason we built the "recency" features (Section 3).

![Fig 6](../results/figures/eda_6_recency_effect.png)

**Other facts** (from `results/eda_summary.txt`):

* `subsystem` is fully decided by the event type (one subsystem per event), so it adds nothing. We drop it.
* Missing sensor values: 0% to 1.6% of rows per sensor. We fill them and add "is missing" flags.
* Two sensor pairs are near-copies: temperature vs `temp_probe_b` (r = 0.61), vibration vs
  `vibration_probe_b` (r = 0.80). We keep both; trees and neural nets handle this.
* Time gap between events: mean 1.18, median 0.96, maximum 7.5.

---

## 2. How we validate

The test set is used **only once**, at the very end. Every decision is made on a local validation split:

1. Split the 6,500 training histories into 80% train-part (5,200) and 20% validation-part (1,300).
   We split by **history**, not by row, so the same machine is never on both sides.
2. For each validation history, pick **one random cut point** between 90 and 220 (like the test set).
   The model sees the events before the cut and must predict the event at the cut.
3. Everything learned from data (category codes, sensor scaling, models) is fitted on the train-part only.
4. All features use only the events before the cut. Nothing from the future is used.

All seeds are fixed (`SEED = 42`). To know how much noise there is, we trained the best GRU
again with seeds 1 and 2: it scored 1.4465, 1.4443 and 1.4467. So **differences smaller than about
0.003 are noise** and we do not treat them as real.

---

## 3. Features (representation)

### 3.1 For the classical models (`eventflow/features.py`, 222 features in 6 groups)

| Group | What it is | Why we expected it to help |
|---|---|---|
| lags | the last 5 events (one-hot) | "what just happened" (Fig. 3) |
| counts | how often each event appeared in the last 10, last 50, and all events | bursts and the machine's long-term habits |
| recency | how many steps / how much time since each event type last happened | Fig. 6 |
| gaps | last gap, average gaps over 5 / 20 / all events, gap trend | events coming faster may mean trouble |
| sensors | last value, 5-event average, 20-event change and slope of each of the 16 sensors, missing counts | sensors move before warnings |
| context | last severity, shift, operator, device, firmware; prefix length; time | different machines behave differently |

For training, we cut each train-part history at 20 random points (at least 30 events in), so
each history gives 20 examples.

### 3.2 For the neural networks (`eventflow/deep.py`)

The networks get the raw history, one vector per event:
event-type embedding + embeddings of the 5 context columns + 16 scaled sensors + 16 missing flags
+ log of the time gap. The network itself must learn things like recency.

### 3.3 Which features helped (measured on validation)

**Gradient boosting: remove one group at a time** (reference: 1.5154):

| Experiment | Val log loss | Change |
|---|---|---|
| without **recency** | 1.5754 | **+0.060** (much worse) |
| without counts | 1.5306 | +0.015 |
| without context | 1.5209 | +0.006 |
| without sensors | 1.5205 | +0.005 |
| without gaps | 1.5184 | +0.003 (noise) |
| without lags | 1.5176 | +0.002 (noise) |
| **only** lags | 1.6090 | +0.094 |
| **only** lags + counts + recency | 1.5179 | +0.003 (noise) |
| 5 training cuts per history (instead of 20) | 1.5601 | +0.045 |
| 40 training cuts per history | 1.5091 | −0.006 |

![GBM ablation](../results/figures/model_ablation_gbm.png)

A second check (shuffle one group in the validation data and see how much worse the model gets)
says the same: recency +1.02, counts +0.07, sensors +0.04, the rest under +0.02.

![GBM importance](../results/figures/model_gbm_group_importance.png)

**What this means, plainly:**

* **Recency features helped the most.** This is what Fig. 6 suggested.
* **Features that did not help:** time gaps, the last-5-events one-hot (lags), and context.
  Lags do not help because recency and counts already contain the same information.
  A model with only lags + counts + recency is as good as the full model.
* **Sensors help only a little** (+0.005), even though there are 16 of them. Most of their signal
  is already in the event type.
* **More training examples per history helps.** 5 → 20 cuts is a big gain. 20 → 40 is a small gain.
  We kept 20 for all other runs to keep training time reasonable.

---

## 4. Models

We compared five approaches. Three are simple baselines, one is a classical ML model, and two are
deep networks (the assignment asks for at least one classical and two deep).

| Model | Type | What it uses |
|---|---|---|
| Uniform | baseline | nothing; 1/14 for every class |
| Transition table | baseline | only the previous event (counts with +1 smoothing) |
| Logistic regression | classical, linear | (a) only the current event row; (b) all 222 features |
| **Gradient boosting (GBM)** | classical, trees | the 222 features of Section 3.1 |
| **GRU** | deep, recurrent | the full raw history, read event by event |
| **Transformer** | deep, attention | the full raw history, every event can look at every earlier event |

**How each one works and why we picked it:**

* **Gradient boosting** (`HistGradientBoostingClassifier`) builds many small decision trees, each one
  fixing the mistakes of the previous ones. *Why:* it is the standard strong model for
  table-shaped data. *Strength:* fast, and easy to see which features matter.
  *Weakness:* it only knows what we put into the 222 features; it cannot discover new patterns
  in the raw history.
* **GRU** reads the history one event at a time and keeps a memory vector that it updates at each step.
  At every position it predicts the next event, so one history gives ~180 training examples.
  *Why:* the data is an ordered sequence, and recency matters most, which fits a step-by-step memory.
  *Strength:* learns its own features from the raw history. *Weakness:* slower to train, harder to explain.
* **Transformer** (causal, so it cannot look at future events) lets every event look directly at all
  earlier events. *Why:* to test if direct access to far-back events helps more than a memory vector.
  *Weakness:* it has no built-in sense of order and "recent", so it must learn this from position
  information, and it needs more data to do so.

Training details for both networks: AdamW, learning rate 0.002, weight decay 1e-4, batch 64,
up to 20 epochs, early stopping after 4 epochs without improvement on validation (we keep the best epoch).

### 4.1 Tuning (validation log loss)

Each model was tuned with a small grid. The best setting is in **bold**.

| Gradient boosting | Val | | GRU (2 layers) | Val | | Transformer | Val |
|---|---|---|---|---|---|---|---|
| **lr 0.1, 31 leaves, L2 10** | **1.5154** | | **width 256, dropout 0.3** | **1.4465** | | **width 128, 4 layers** | **1.5216** |
| lr 0.05, 31 leaves, L2 1 | 1.5182 | | width 128, dropout 0.1 | 1.4529 | | width 128, 2 layers | 1.5386 |
| lr 0.1, 15 leaves, L2 1 | 1.5242 | | width 256, dropout 0.1 | 1.4553 | | width 64, 4 layers | 1.5547 |
| lr 0.1, 31 leaves, L2 0 | 1.5314 | | width 128, dropout 0.3 | 1.4560 | | width 128, 2 layers, dropout 0.3 | 1.5589 |
| lr 0.1, 31 leaves, L2 1 | 1.5320 | | width 64, dropout 0.1 | 1.4747 | | width 64, 2 layers | 1.5725 |
| lr 0.1, 63 leaves, L2 1 | 1.5347 | | width 64, dropout 0.3 | 1.4872 | | width 128, 2 layers, lr 0.0005 | 1.5858 |

(Full tables with accuracy, epochs and parameter counts: `results/tables/tuning_*.md`.
For the GBM, the number of trees was picked by watching validation loss after every tree.)

**What we learned from tuning:**

* GBM: stronger regularisation (L2 = 10) and fewer, smaller trees are better. The model overfits fast.
* GRU: bigger is better (64 → 256), and dropout 0.3 is needed at width 256 to control overfitting.
* Transformer: more layers help, a lower learning rate is clearly worse (it learns too slowly in 20 epochs).

**Overfitting control.** The learning curves of the final models (below) show training and validation
loss going down together. The validation loss flattens after ~10 epochs, and early stopping keeps the
best epoch. There is no large gap between the two lines, so the models are not badly overfitting.

![Learning curves](../results/figures/model_learning_curves_final.png)

### 4.2 Deep model ablations (GRU, one change at a time)

Reference: the best GRU, 1.4465. Noise level: about ±0.003.

| Experiment | Val log loss | Change |
|---|---|---|
| no sensors | 1.4487 | +0.002 (noise) |
| no time gaps | 1.4564 | +0.010 |
| no context columns | 1.4473 | +0.001 (noise) |
| events only (no sensors, gaps, context) | 1.4616 | +0.015 |
| sees only the last 60 events | 1.5830 | +0.137 |
| sees only the last 20 events | 1.5532 | +0.107 |
| sees only the last 5 events | 1.6121 | +0.166 |

![GRU ablation](../results/figures/model_ablation_gru.png)

**What this means, plainly:**

* **Long memory is the most important part of the GRU.** Cutting the history to 5, 20 or 60 events
  makes it much worse (+0.11 to +0.17). The model uses information from far back, for example
  "when was the last maintenance check" or "how often does this machine fail".
  (The 60-event model scoring worse than the 20-event one is surprising. With short windows the model is
  trained on random windows, which changes training too; we did not study this further.)
* **The event types alone get almost all of the performance** (1.4616 vs 1.4465). Time gaps
  add a small real gain (0.010). Sensors and context add nothing measurable.
* This agrees with the GBM results: the order and timing of events matters, the measurements matter very little.

---

## 5. Results

### 5.1 Final model choice (on validation only)

We tried mixing the three models' probabilities. Weights (step 0.1) and a "temperature"
(which makes the probabilities a bit sharper or softer) were chosen **on validation only**:
**0.9 × GRU + 0.1 × GBM + 0 × Transformer, temperature 0.98**.

### 5.2 Test results (the test set was used once, here)

| Model | Val log loss | **Test log loss** | Test accuracy |
|---|---|---|---|
| Uniform 1/14 | 2.639 | 2.639 | 0.056 |
| Transition table (previous event) | 1.776 | 1.807 | 0.432 |
| Logistic regression (current row only) | 1.742 | 1.752 | 0.458 |
| Logistic regression (all 222 features) | 1.598 | – | – |
| Gradient boosting | 1.515 | 1.519 | 0.543 |
| Transformer | 1.522 | 1.526 | 0.541 |
| GRU | 1.446 | 1.470 | 0.550 |
| Average of GBM + GRU | 1.457 | 1.469 | 0.558 |
| Average of GRU + Transformer | 1.462 | 1.478 | 0.559 |
| **Final ensemble** | **1.444** | **1.465** | 0.551 |

![Comparison](../results/figures/model_comparison.png)

* Our baselines match the reference scores in the assignment (1.81 and 1.75), so the pipeline is correct.
* The final model is **0.34 better than the transition table** and **0.29 better than logistic regression**.
* Test loss is a little higher than validation loss (1.465 vs 1.444). This is normal: we picked the
  best settings on validation, so validation is slightly optimistic. The ranking of the models is the
  same on validation and test.
* The mix barely beats the GRU alone (0.005 on test). The GRU already contains almost everything
  the GBM knows.

More numbers on validation (`results/tables/model_summary_val.md`):
the final model gives on average 0.40 probability to the true event,
the true event is its top guess 54% of the time, and in its top 3 guesses 79% of the time.

### 5.3 Why the GRU is the best

* GRU vs GBM: the GBM only sees our 222 features. The GRU sees the whole history and learns
  its own features. The ablations show that long-range information matters, and our hand-made
  features only capture part of it.
* GRU vs Transformer: recency is the strongest signal (Fig. 6). A GRU naturally gives more weight
  to recent events, because its memory is updated step by step. A Transformer must learn "recent"
  from position information. With 5,200 histories and 20 epochs it did not learn this as well.

---

## 6. Error analysis (final model)

### 6.1 Which events are hard

![Per class](../results/figures/model_per_class_logloss.png)

Test set (`results/error_analysis_test.txt`):

| True next event | Count | Log loss | Accuracy | Share of all loss |
|---|---|---|---|---|
| RECOVERY | 283 | 0.42 | 95% | 9% |
| COOLING_FAULT | 90 | 1.16 | 69% | 8% |
| TEMP_WARNING | 91 | 1.40 | 50% | 10% |
| VIBRATION_WARNING | 102 | 1.59 | 54% | 12% |
| MAINTENANCE_CHECK | 123 | 1.64 | 32% | **15%** |
| COMPONENT_REPLACED | 50 | 2.38 | 18% | 9% |
| EMERGENCY_STOP | 34 | 2.88 | 12% | 7% |
| LOAD_DECREASE | 18 | 3.36 | 0% | 5% |
| PRESSURE_WARNING | 12 | 4.25 | 0% | 4% |
| CONTROL_ALERT | 6 | 4.10 | 0% | 2% |

* **Frequent, bursty events are easy.** `RECOVERY` is predicted correctly 95% of the time.
* **Rare events are very hard.** For `PRESSURE_WARNING`, `CONTROL_ALERT`, `LOAD_DECREASE` and
  `ROUTINE_CHECK` the model is never right with its top guess, and it pays 3–4 log loss each time.
  These rare events still cause about 18% of all loss.
* **`MAINTENANCE_CHECK` causes the most total loss (15%).** It is common, but it does not follow a
  clear previous event. It is mostly confused with `VIBRATION_WARNING`, `RECOVERY` and `COOLING_FAULT`.

### 6.2 Confusion matrix and calibration

![Confusion](../results/figures/model_confusion_matrix_val.png)

Most common mistakes (test): true `MAINTENANCE_CHECK` → predicted `VIBRATION_WARNING` (27 times),
`MAINTENANCE_CHECK` → `RECOVERY` (20), `VIBRATION_WARNING` → `RECOVERY` (18), `LOAD_INCREASE` → `RECOVERY` (17).
When the model is unsure, it falls back to `RECOVERY`, the most common class.

![Calibration](../results/figures/model_calibration.png)

**Calibration** means: when the model says "70%", does it happen 70% of the time? The points are close
to the diagonal for all models, so the probabilities are honest. This is important for log loss.
The temperature the ensemble picked is 0.98, almost 1, which confirms that little correction was needed.

**Confidently wrong predictions:** 7.6% of test samples have top guess above 0.6 *and* are wrong.
These 7.6% cause 16.8% of the total loss. Since `RECOVERY` is the class the model is most
confident about, and wrong guesses fall back to `RECOVERY` (Section 6.2), many of these are likely
cases where a `RECOVERY` burst ends earlier than expected.

### 6.3 Does a longer history help?

![By length](../results/figures/model_loss_by_prefix_length.png)

No clear trend. Test loss by prefix length: 90–120: 1.45, 120–150: 1.38, 150–180: 1.48, 180–220: 1.53.
Once the model has seen ~90 events, more history does not make the next event easier to predict.

### 6.4 Limitations

* Rare classes are still predicted poorly. More data or class weighting might help, but class weighting
  usually makes log loss worse on the common classes.
* Small grids: we tried 6 settings per model, not a large search.
* The sensors are used, but give almost nothing. We may be missing a better way to use them.
* Validation has only 1,300 examples (one per history). Differences below ~0.003 are noise.

---

## 7. Generative event-sequence analysis

### 7.1 How we generate

* **Generator:** a separate, smaller GRU (width 128, 2 layers). It sees **only event types and time gaps**,
  because sensor values for future steps do not exist. It has two outputs: the next event, and the
  time gap to the next event (16 gap bins). On normal next-event prediction it scores 1.458 on
  validation, almost as good as the main GRU (1.446). This matches the ablation: events alone are almost enough.
* **Prefixes:** 200 validation histories (never used to train the generator). Each is cut at a random
  point, leaving at least 30 real events after the cut.
* **Sampling:** from each prefix we generate **10 continuations of 30 steps** (200 × 10 × 30 = 60,000 events).
  At each step: sample the next event from the predicted probabilities (divided by a temperature),
  then sample a gap bin, then a gap inside that bin, append both and repeat.
  We **sample** at every step. We never just take the top guess (no greedy decoding).
  Temperatures 0.8, 1.0 and 1.2 were tried. 1.0 is the main setting.
* **Comparison:** generated continuations vs the **real 30 events** that came after each prefix.
  We also compare two simple generators:
  *unigram* (random events with the right overall frequencies, no order at all) and
  *bigram Markov* (next event depends only on the previous event).
  The row "real vs real" compares two halves of the real continuations. It shows how much the
  numbers differ just because of sampling noise. Values near that row are "as good as real".

### 7.2 Example rollouts (temperature 1.0, first 12 steps)

```
Prefix TR06424 ends with: MAINTENANCE COOLING_ACT MAINTENANCE RECOVERY RECOVERY
  REAL : RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY ...
  GEN1 : RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY ...
  GEN2 : RECOVERY RECOVERY LOAD_DECR RECOVERY RECOVERY RECOVERY RECOVERY RECOVERY MAINTENANCE VIBRATION ...

Prefix TR02134 ends with: RECOVERY RECOVERY MAINTENANCE CONTROL_ALERT LOAD_INCREASE
  REAL : RECOVERY COMPONENT LOAD_INCR RECOVERY MAINTENANCE RECOVERY RECOVERY SENSOR_RES PRESSURE ...
  GEN1 : VIBRATION SENSOR_RES EMERGENCY VIBRATION MAINTENANCE MAINTENANCE EMERGENCY VIBRATION ...
  GEN3 : TEMP_WARN MAINTENANCE MAINTENANCE VIBRATION VIBRATION VIBRATION TEMP_WARN COOLING_FAULT ...
```

More examples: `results/generation_examples.txt`. In the first example the generator continues the
`RECOVERY` burst like the real data. In the second (an unusual history) the samples are very different
from each other and from reality. Both are plausible-looking, but they are not the real future.

### 7.3 Quantitative diagnostics

| Aspect | Diagnostic | GRU T=1.0 | Bigram Markov | Unigram | Real vs real |
|---|---|---|---|---|---|
| Marginal | JS divergence of event frequencies (lower = better) | **0.0006** | 0.0038 | 0.0047 | 0.0099 |
| Order (2 events) | JS of bigram frequencies | **0.0061** | 0.0114 | 0.1522 | 0.0382 |
| Order (3 events) | JS of trigram frequencies | **0.077** | 0.118 | 0.357 | 0.183 |
| Bursts | JS of run-length distribution | **0.0007** | 0.0034 | 0.0388 | 0.0025 |
| Long range | conditioning gain (higher = better) | **0.070** | 0.008 | 0.003 | – |
| Diversity | distinct 4-grams ratio | 0.41 | 0.48 | 0.62 | 0.41 |
| Diversity | duplicate continuations from same prefix | 0% | 0% | 0% | – |
| Memorisation | share of 10-grams found in training data | 0.30 | 0.15 | 0.00 | 0.34 |
| Memorisation | exact copies of a 30-step training window | 0% | 0% | 0% | 0% |
| Timing | Wasserstein distance of time gaps | 0.13 | – | – | 0.07 |
| Timing | mean gap (real ≈ 1.10–1.18) | 1.23 | – | – | 1.10 |

(Full table incl. T = 0.8 and 1.2 and the drift over steps 1–10 / 11–20 / 21–30:
`results/tables/generation_diagnostics.md`.)

![Generation diagnostics](../results/figures/generation_diagnostics.png)
![Generation comparison](../results/figures/generation_comparison.png)

**How to read "conditioning gain":** for each prefix, we measure how close its generated continuations
are to *its own* real future, and how close they are to the real future of a *random other* prefix.
The gain is the difference. If it is 0, the generator ignores the prefix. The GRU has a gain of 0.07;
the Markov chain 0.008 and unigram 0.003.

### 7.4 What the generator does well and where it fails

* **Marginal realism: good.** The event frequencies match the real ones very closely (JS 0.0006).
  But unigram also gets this almost right while producing nonsense order. So this alone proves little.
* **Local transition quality: good.** Bigram, trigram and burst-length statistics are closer to real than
  both simple generators, and within the noise level of real data. The unigram generator, with correct
  counts but random order, is much worse here (bigram JS 0.15 vs 0.006). This is the diagnostic that
  is sensitive to order.
* **Longer-range structure: partly.** The GRU clearly uses the prefix (gain 0.07 vs ~0 for the
  simple generators), so it carries information over many steps. But generated continuations are
  still almost as far from their own real future (JS 0.096) as unigram samples are (0.124).
  The quality does not get worse over the 30 steps (JS stays at 0.001–0.005 for steps 1–10, 11–20, 21–30),
  so the generator does not drift into unrealistic patterns.
* **Diversity: good, no collapse.** No two of the 10 samples from the same prefix are identical, and the
  distinct-4-gram ratio (0.41) is the same as in real data (0.41). Lower temperature (0.8) gives less
  diversity (0.32); higher (1.2) gives more (0.50) but worse order statistics.
* **Memorisation: none.** No generated 30-step piece is an exact copy of training data. 30% of the
  generated 10-event pieces also appear somewhere in training, but the same is true for 34% of *real*
  held-out continuations. So this is because the event language is repetitive, not because the model copies.
* **Timing: slightly off.** Generated gaps are a bit too long on average (1.23 vs 1.10), and the
  distribution is a bit further from real (Wasserstein 0.13) than real-vs-real noise (0.07).
  The cause: we predict gaps in 16 bins and pick a uniform value inside the bin, which smooths the shape.

**Conclusion:** the GRU is a reasonable sequence generator. It gets the counts, local order, bursts,
and diversity right, and does not memorise. Its weak point is the long-range future of one specific
machine. It produces a *plausible* future, not *the* future.

---

## 8. Reproducibility

* Code: `eventflow/` (one file per step). Run everything with `bash run_all.sh`. See `README.md`.
* Dependencies: `requirements.txt`.
* Experiment log: `results/experiments.csv` – every run, with part, model, setting, split and score.
* Tables in this report: `results/tables/*.md`. Figures: `results/figures/`. Both are rebuilt by
  `python -m eventflow.plots all`.
* No pretrained models and no external data are used. All parameters are trained from scratch on the
  project training data.
