# Exathlon Full Model Result Comparison

## 1. Scope

This report documents the first `full Exathlon` run of the same
incident-forecasting comparison used on SMD.

Scope details:

- dataset: `Exathlon`
- apps included: `app1..6`, `app9`, `app10`
- apps excluded: `app7`, `app8`
- task: predict whether an `incident start` will occur within the next
  `H = 10` steps from the previous `W = 60` steps

This matches the default Exathlon app coverage we prepared locally and is the
main Exathlon comparison to use alongside the SMD report.

Important configuration note:

- this report keeps the shared comparison setting `W = 60`, `H = 10`
- a later Exathlon-specific sweep showed that longer horizons work better on
  Exathlon, especially `60/20` and `120/20`
- see [EXATHLON_WH_SWEEP_2026_03_14.md](./EXATHLON_WH_SWEEP_2026_03_14.md)

## 2. Setup

Shared modeling setup:

- trace-level split stratified by `trace_type`
- resampling: `15s`
- shared PCA projection: `64` components
- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`
- threshold policy: `false_alert_budget`
- validation false-alert budget: `100`

Time-scale interpretation:

| Dataset | Sampling Interval | Window `W` | Horizon `H` | Stride | Real-Time Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| SMD | 1 min | 60 | 10 | 5 | previous `60 min` predicts the next `10 min`, refreshing every `5 min` |
| Exathlon | 15 sec | 60 | 10 | 5 | previous `15 min` predicts the next `2.5 min`, refreshing every `75 sec` |

Models compared:

- `Rule-Based`
- `Logistic Regression`
- `XGBoost`
- `TCN`
- `LSTM`
- `Transformer`

Prepared dataset summary:

- `train_windows = 9,543`
- `val_windows = 5,113`
- `test_windows = 6,392`
- `train_incidents = 42`
- `val_incidents = 14`
- `test_incidents = 25`

Raw evidence:

- [all_model_metrics.csv](evidence/exathlon_model_comparison_2026_03_14/all_model_metrics.csv)
- [test_pr_curve.svg](evidence/exathlon_model_comparison_2026_03_14/test_pr_curve.svg)
- [alert_tradeoff.svg](evidence/exathlon_model_comparison_2026_03_14/alert_tradeoff.svg)
- [metric_panels.svg](evidence/exathlon_model_comparison_2026_03_14/metric_panels.svg)

## 3. Results

| Model | PR-AUC | ROC-AUC | F1 | Event Recall | False Alerts | Mean Lead Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 0.0211 | 0.5751 | 0.0118 | 0.1200 | 502 | 6.67 |
| Logistic Regression | 0.0070 | 0.4688 | 0.0089 | 0.2000 | 884 | 5.20 |
| XGBoost | 0.0273 | 0.8157 | 0.0377 | 0.3200 | 376 | 5.38 |
| TCN | 0.0075 | 0.5129 | 0.0050 | 0.0800 | 780 | 3.00 |
| LSTM | 0.0161 | 0.7318 | 0.0235 | 0.0800 | 189 | 4.00 |
| Transformer | 0.0191 | 0.7683 | 0.0169 | 0.0400 | 38 | 2.00 |

### 3.1 Precision-recall curves

![Exathlon full test precision-recall curves](evidence/exathlon_model_comparison_2026_03_14/test_pr_curve.svg)

### 3.2 Alert tradeoff

![Exathlon full alert tradeoff](evidence/exathlon_model_comparison_2026_03_14/alert_tradeoff.svg)

### 3.3 Top-line comparison

![Exathlon full metric panels](evidence/exathlon_model_comparison_2026_03_14/metric_panels.svg)

## 4. Interpretation

### 4.1 XGBoost is still the best overall model

`XGBoost` is the strongest model on the full Exathlon run:

- best `PR-AUC`
- best `ROC-AUC`
- best `F1`
- best `event_recall`

It is not the lowest-alert model, but it is the best balance between ranking
quality and useful incident coverage.

### 4.2 Transformer is the cleanest deep-model operating point

Among the deep models, `Transformer` gives the lowest false-alert count by a
large margin:

- `false_alerts = 38`
- `total_alerts = 39`

That operating point is much cleaner than `LSTM` and `TCN`, but the model pays
for it with low coverage:

- `event_recall = 0.04`

So the current Transformer result is operationally conservative rather than
strongly predictive.

### 4.3 LSTM is the strongest recall-oriented deep model, but still trails XGBoost

`LSTM` improves substantially over `TCN` and achieves the best `F1` among the
deep models:

- `PR-AUC = 0.0161`
- `F1 = 0.0235`
- `false_alerts = 189`

This is a meaningful result, but it still stays behind `XGBoost` on both
ranking quality and incident coverage.

### 4.4 TCN does not transfer well to this Exathlon setup

`TCN` was the weakest learned model on the full Exathlon run:

- `PR-AUC = 0.0075`
- `event_recall = 0.08`
- `false_alerts = 780`

That combination makes it hard to justify as the main sequence model for the
current submission.

### 4.5 Rule-based and logistic baselines highlight why ranking quality matters

The `rule-based` and `logistic regression` baselines can recover some
incidents, but both produce poor operational tradeoffs:

- `rule-based`: many false alerts
- `logistic regression`: the worst ranking quality among all models

This is useful evidence that the task is not solved by a naive thresholding
policy or a weak linear classifier.

## 5. Comparison With Exathlon Partial

The full Exathlon run changes the story from the `app1..6` partial benchmark:

- on the partial benchmark, `LSTM` looked much more competitive on recall
- on the full benchmark, `XGBoost` becomes the clear winner again
- `Transformer` becomes the most conservative deep model

My current interpretation is that the additional `app9` and `app10` traces make
the benchmark more heterogeneous, which favors the stronger tree baseline and
exposes calibration weaknesses in the neural models.

## 6. Main Takeaway

The Exathlon full comparison strengthens the project conclusion:

- `XGBoost` is the best current main model on both `SMD` and `Exathlon`
- neural sequence models are informative comparisons, but not current winners
- `Transformer` is viable as a low-alert deep baseline
- `LSTM` is viable as a stronger temporal baseline than `TCN`
- the shared `60/10` Exathlon setup is useful for comparison, but not the
  best Exathlon-specific time scale

That is a stronger submission story than forcing a neural model to be the
winner without evidence.

## 7. Limitations

- Exathlon preprocessing is heavier than SMD and requires zip compatibility
  handling because some traces are stored as multipart archives
- the current setup uses shared `PCA(64)` to make the all-model comparison
  tractable
- deep models are still using relatively simple recipes compared with large
  production sequence models
- threshold selection is validation-driven under a shared false-alert budget,
  which is realistic for alerting but can favor conservative operating points

## 8. Files Produced

Config:

- [exathlon_model_comparison.yaml](../configs/exathlon_model_comparison.yaml)

Artifacts:

- `artifacts/exathlon_model_comparison_2026_03_14/baselines`
- `artifacts/exathlon_model_comparison_2026_03_14/tcn`
- `artifacts/exathlon_model_comparison_2026_03_14/lstm`
- `artifacts/exathlon_model_comparison_2026_03_14/transformer`
