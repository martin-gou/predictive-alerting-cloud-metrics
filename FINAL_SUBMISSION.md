# Final Submission

## 1. Task

The assignment is to predict whether an incident will occur within the next `H`
time steps using the previous `W` steps of one or more operational metrics.

I implemented this as a supervised sliding-window forecasting pipeline for
cloud and cluster monitoring data. The main benchmark is `Exathlon`, and `SMD`
is used as a precursor benchmark to validate the formulation and training
pipeline before moving to the stronger dataset.

## 2. Problem Formulation

### 2.1 Input and target

Each training example is a sliding window:

- input: the previous `W` steps of a multivariate metric stream
- target: whether an `incident start` occurs within the next `H` steps

This is a forecasting task, not a pure anomaly-detection task.

### 2.2 Why incident starts

I intentionally label windows by future `incident start`, not simply by whether
future points are anomalous.

This matters because a predictive alerting system should trigger before an
incident begins, rather than only detect that the system is already in an
abnormal state.

### 2.3 Leakage control

Windows that already overlap an ongoing incident are dropped. Without this, the
task would collapse into near-term anomaly detection instead of predictive
alerting.

I also use chronological train/validation/test splits to avoid temporal
leakage.

## 3. Datasets

I first surveyed several public datasets for predictive alerting on operational
metrics, including `SMD`, `Exathlon`, `NAB`, and the `AIOps KPI` benchmark.
The final choice was to use two datasets with different roles:

- `SMD` as a smaller precursor benchmark, to validate the formulation and the
  end-to-end training and evaluation pipeline.
- `Exathlon` as the main benchmark, because it is more realistic and better
  suited to the final model comparison.

### 3.1 Main dataset: Exathlon

`Exathlon` is the main benchmark in the final submission because it is more
representative of operational monitoring traces. It contains Spark application
monitoring data with labeled anomaly intervals, which makes it a better fit
for a realistic cloud-metrics alerting scenario than the smaller precursor
dataset.

Main setup:

- apps included: `app1..6`, `app9`, `app10`
- apps excluded: `app7`, `app8`
- resampling: `15s`
- shared PCA projection: `64` components

At the shared `60/10` comparison setting, the prepared data contains:

- `train_windows = 9,543`
- `val_windows = 5,113`
- `test_windows = 6,392`
- `train_incidents = 42`
- `val_incidents = 14`
- `test_incidents = 25`

### 3.2 Precursor dataset: SMD

`SMD` was used first to validate the sliding-window formulation, labeling
logic, baseline implementation, and alert evaluation pipeline. Compared with
`Exathlon`, it is smaller and simpler, so I used it as an earlier-stage
precursor experiment rather than the main final benchmark.

This helped establish that the core pipeline worked before moving to a more
realistic and more demanding comparison on `Exathlon`.

## 4. Time Scale

The same nominal `W/H` values mean different real-world durations on the two
datasets.

| Dataset | Sampling Interval | Window `W=60` | Horizon `H=10` | Stride `=5` |
| --- | ---: | ---: | ---: | ---: |
| SMD | 1 min | 60 min history | 10 min forecast | 5 min refresh |
| Exathlon | 15 sec | 15 min history | 2.5 min forecast | 75 sec refresh |

For Exathlon, I later ran an explicit `W/H` sweep and found that longer
horizons work better than the initial shared setup.

## 5. Models

I compared both classical and neural models. The model set was chosen to cover
simple alerting heuristics, standard machine-learning baselines, and
representative sequence models, rather than assuming that a more complex neural
architecture would necessarily perform best.

### 5.1 Classical baselines

- `Rule-Based`: this is the most primitive alerting baseline and approximates
  how many monitoring systems start, for example with fixed thresholds or
  simple deviation rules. I included it to check whether the learned models are
  meaningfully better than a naive alerting policy.
- `Logistic Regression`: this is a standard linear classifier on handcrafted
  window features. It is fast, interpretable, and provides a clean baseline
  before moving to more expressive non-linear models.
- `XGBoost`: this is a strong gradient-boosted tree model for tabular
  classification. In this project, each time window is summarized into
  statistical features, so the task is close to a structured tabular prediction
  problem. `XGBoost` is a strong choice because it captures non-linear feature
  interactions, works well on medium-sized datasets, and is usually robust in
  imbalanced classification settings.

### 5.2 Neural sequence models

- `TCN`: Temporal Convolutional Networks are a standard sequence-modeling
  baseline based on causal 1D convolutions. I included `TCN` because it is a
  strong non-recurrent sequence model, trains efficiently, and can model
  temporal patterns within a fixed observation window.
- `LSTM`: this is a representative recurrent time-series model. I chose `LSTM`
  instead of a plain `RNN` because it is more stable to train and better at
  preserving gradients over longer temporal dependencies through gating. It is
  also a more established recurrent baseline than vanilla `RNN`. Relative to
  `GRU`, `LSTM` is slightly heavier, but it remains one of the most standard
  recurrent baselines for this kind of task.
- `Transformer`: I included a Transformer encoder because attention-based
  architectures have been highly effective across many modern machine-learning
  domains. The goal here was to test whether self-attention could learn useful
  precursor patterns directly from raw multivariate windows.

### 5.3 Representation follow-up

- `StatsTransformer`: this follow-up model feeds a Transformer the same
  handcrafted window statistics used by `XGBoost`. I included it to separate
  two questions: whether the raw Transformer underperforms because of the model
  class itself, or because the input representation is less favorable than the
  handcrafted statistical features.

Overall, this model set was designed to answer a concrete modeling question:
does predictive alerting on cloud metrics benefit more from strong handcrafted
features plus a robust tabular learner, or from end-to-end sequence models on
raw windows?

## 6. Feature Design

For `Logistic Regression` and `XGBoost`, each window is converted into summary
statistics:

- mean
- standard deviation
- minimum
- maximum
- last value
- last minus first
- slope

This turns each window into a tabular classification example.

The neural models consume either:

- the raw window (`TCN`, `LSTM`, raw `Transformer`)
- or the same handcrafted feature family grouped into tokens
  (`StatsTransformer`)

## 7. Training Setup

Shared settings:

- sliding-window forecasting
- chronological splits
- validation-based threshold selection
- cooldown-aware event evaluation
- negative downsampling on training (`negative_ratio_train = 5`)

Representative model settings:

- `XGBoost`: `300` trees, `max_depth = 6`, `learning_rate = 0.05`,
  `subsample = 0.8`, `colsample_bytree = 0.8`
- `LSTM`: hidden size `64`, `2` layers
- `Transformer`: `d_model = 64`, `4` heads, `2` layers

Deep models are trained with Adam, early stopping, and validation PR-AUC model
selection.

## 8. Evaluation Setup

### 8.1 Ranking metrics

I report:

- `PR-AUC`
- `ROC-AUC`
- `precision`
- `recall`
- `F1`

`PR-AUC` is the most important ranking metric because the task is highly
imbalanced.

### 8.2 Alert-level metrics

Because the task is about predictive alerting, I also report:

- `event_recall`
- `false_alerts`
- `total_alerts`
- `mean_lead_time`
- `median_lead_time`

### 8.3 Threshold policy

A prediction score is not itself an alerting policy. I therefore evaluate using
explicit threshold selection rules on validation data.

The default policy is:

- `false_alert_budget`
- `max_false_alerts = 100`
- `cooldown_steps = 10`

This makes the evaluation closer to a real alerting system than reporting only
untuned classification scores.

## 9. Main Results

### 9.1 SMD precursor result

On the shared SMD comparison, `XGBoost` was the strongest model and clearly
outperformed the first neural baselines.

This justified using it as the baseline to beat on Exathlon.

Reference report:

- [SMD_precursor_experiment.md](./docs/SMD_precursor_experiment.md)

### 9.2 Exathlon shared same-condition comparison

The first Exathlon comparison kept the same nominal `W/H` setting as SMD:

- `W = 60`
- `H = 10`

Results:

| Model | PR-AUC | F1 | Event Recall | False Alerts |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.0273 | 0.0377 | 0.3200 | 376 |
| LSTM | 0.0161 | 0.0235 | 0.0800 | 189 |
| Transformer | 0.0191 | 0.0169 | 0.0400 | 38 |
| TCN | 0.0075 | 0.0050 | 0.0800 | 780 |

At this stage, `XGBoost` was already the best overall model.

Reference report:

- [EXATHLON_MODEL_COMPARISON_2026_03_14.md](./docs/EXATHLON_MODEL_COMPARISON_2026_03_14.md)

### 9.3 Exathlon-specific time-scale sweep

Because `60/10` was inherited from SMD, I then ran an Exathlon-specific search
over `W` and `H`.

Best `XGBoost` results from the sweep:

| Objective | Window | Horizon | PR-AUC | F1 | Event Recall | False Alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best PR-AUC | 120 | 20 | 0.0663 | 0.1014 | 0.3636 | 236 |
| Best Event Recall | 60 | 20 | 0.0539 | 0.1005 | 0.4400 | 283 |

This changed the main Exathlon conclusion in an important way:

- Exathlon prefers longer horizons than the original shared `60/10` setup
- the original same-condition comparison underestimated what the best Exathlon
  baseline could do

Reference report:

- [EXATHLON_WH_SWEEP_2026_03_14.md](./docs/EXATHLON_WH_SWEEP_2026_03_14.md)

### 9.4 Neural follow-up on tuned Exathlon settings

I reran `LSTM` and `Transformer` on the two strongest Exathlon time scales:

- recall-oriented: `60/20`
- ranking-oriented: `120/20`

Most important result:

| Model | Setting | PR-AUC | F1 | Event Recall | False Alerts |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | 120/20 | 0.0663 | 0.1014 | 0.3636 | 236 |
| LSTM | 120/20 | 0.0543 | 0.0213 | 0.0455 | 4 |
| Transformer | 120/20 | 0.0132 | 0.0044 | 0.0455 | 213 |

Interpretation:

- `LSTM` becomes much more competitive on ranking quality at `120/20`
- but under the default threshold policy it remains too conservative
- `Transformer` does not improve in the same way

Reference report:

- [EXATHLON_NEURAL_FOLLOWUP_2026_03_14.md](./docs/EXATHLON_NEURAL_FOLLOWUP_2026_03_14.md)

### 9.5 Threshold-policy follow-up

To test whether the tuned `LSTM` was weak or simply over-conservative, I ran a
saved-prediction threshold-policy comparison.

For `LSTM @ 120/20`:

| Policy | Event Recall | F1 | False Alerts |
| --- | ---: | ---: | ---: |
| `false_alert_budget_100` | 0.0455 | 0.0213 | 4 |
| `false_alert_budget_300` | 0.4091 | 0.0867 | 272 |

This shows that the model learned useful ranking signal, but its performance is
highly sensitive to the alerting rule.

For `XGBoost @ 120/20`:

| Policy | Event Recall | F1 | False Alerts |
| --- | ---: | ---: | ---: |
| `false_alert_budget_100` | 0.3636 | 0.1014 | 236 |
| `false_alert_budget_300` | 0.5000 | 0.1013 | 345 |

So even after relaxing the threshold policy for `LSTM`, `XGBoost` remains the
more stable operational model.

Reference report:

- [EXATHLON_POLICY_FOLLOWUP_2026_03_14.md](./docs/EXATHLON_POLICY_FOLLOWUP_2026_03_14.md)

### 9.6 Feature-representation follow-up

I also tested whether the `Transformer` would improve if it consumed the same
handcrafted statistical features used by `XGBoost` instead of the raw sequence.

At `Exathlon 120/20`:

| Model | PR-AUC | Event Recall |
| --- | ---: | ---: |
| XGBoost | 0.0663 | 0.3636 |
| Raw Transformer | 0.0132 | 0.0455 |
| StatsTransformer | 0.0431 | 0.1818 |

This shows that the handcrafted features do contain valuable signal for a
Transformer, but `XGBoost` still exploits them better in this project.

Reference report:

- [EXATHLON_STATS_TRANSFORMER_2026_03_15.md](./docs/EXATHLON_STATS_TRANSFORMER_2026_03_15.md)

## 10. Final Recommendation

If I had to choose one model for a realistic predictive alerting prototype from
this project, I would choose:

- dataset setting: `Exathlon`
- model: `XGBoost`
- time scale: `W = 120`, `H = 20`
- threshold policy: validation-selected `false_alert_budget`

Why:

- strongest ranking quality
- strongest or near-strongest alert-level tradeoff
- more stable than the neural models under threshold changes
- simpler to train, tune, and explain

The strongest neural alternative is:

- `LSTM @ 120/20`

But I would treat it as a promising follow-up model, not the main deployed
candidate, because its performance is much more threshold-sensitive.

## 11. Limitations

- `Exathlon` is still a benchmark, not a live cloud production environment
- incident labels are derived from benchmark ground truth and may not capture
  every real alerting nuance
- threshold selection is validation-driven and can materially change the neural
  model operating point
- the deep models use relatively simple recipes; stronger calibration or loss
  design could improve them further
- the current final comparison is optimized for modeling rigor, not for a full
  deployment stack

## 12. Adapting This to a Real Alerting System

A real deployment would look like this:

1. ingest metrics from a monitoring system such as Prometheus
2. maintain rolling windows per service or host
3. compute the same window features used in training
4. score each window with the trained model
5. apply a threshold plus cooldown rule
6. deduplicate or suppress repeated alerts
7. log alerts and outcomes for retraining, alert could be notified by Email Alerting in Prometheus.
8. periodically recalibrate thresholds and retrain as data drifts

From the DevOps and MLOps side:

1. The services and the incident prediction services are running inside Kubernetes Pod.
2. The services metrics and prediction are exposed to Prometheus, the incident prediction service runs detection periodically.
3. The retraining flow of the incident prediction could be implemented using MLOps.

## 13. Reproducibility

Install:

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Download Exathlon:

```bash
bash scripts/download_exathlon.sh
```

Run tests:

```bash
.venv/bin/pytest
```

Reproduce the main Exathlon benchmark:

```bash
.venv/bin/python scripts/train_baselines.py --config configs/exathlon_model_comparison.yaml --output-subdir exathlon_model_comparison_2026_03_14/baselines
.venv/bin/python scripts/train_tcn.py --config configs/exathlon_model_comparison.yaml
.venv/bin/python scripts/train_lstm.py --config configs/exathlon_model_comparison.yaml
.venv/bin/python scripts/train_transformer.py --config configs/exathlon_model_comparison.yaml
```

Reproduce the Exathlon `W/H` sweep:

```bash
.venv/bin/python scripts/run_baseline_sweep.py --config configs/exathlon_wh_sweep.yaml
```

## 14. Repository

The repository contains:

- configurations under `configs/`
- runnable scripts under `scripts/`
- implementation code under `src/incident_forecasting/`
- tests under `tests/`
- experiment reports and evidence under `docs/`

Current test status: `10 passed`.
