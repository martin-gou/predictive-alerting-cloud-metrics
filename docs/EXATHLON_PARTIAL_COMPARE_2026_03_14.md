# Exathlon Partial Comparison

Updated: 2026-03-14

## 1. Scope

This report documents the first Exathlon run of the same incident-forecasting
comparison used on SMD.

Important scope note:

- this is a `partial Exathlon` benchmark over `app1..6`
- it uses the official Exathlon trace format and ground-truth table
- it does **not** yet include `app9` and `app10`

I am keeping this distinction explicit because the goal is to report what was
actually run, not overstate it as a full-benchmark result.

## 2. Setup

Shared modeling setup:

- dataset: `Exathlon` traces from `app1..6`
- trace-level split stratified by `trace_type`
- resampling: `15s`
- shared PCA projection: `64` components
- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`
- threshold policy: `false_alert_budget`
- validation false-alert budget: `100`

Models compared:

- `Rule-Based`
- `Logistic Regression`
- `XGBoost`
- `TCN`
- `LSTM`
- `Transformer`

Prepared dataset summary:

- `train_windows = 7,099`
- `val_windows = 2,198`
- `test_windows = 4,272`
- `train_incidents = 33`
- `val_incidents = 5`
- `test_incidents = 19`

Raw evidence:

- [all_model_metrics.csv](evidence/exathlon_partial_compare_2026_03_14/all_model_metrics.csv)
- [test_pr_curve.svg](evidence/exathlon_partial_compare_2026_03_14/test_pr_curve.svg)
- [alert_tradeoff.svg](evidence/exathlon_partial_compare_2026_03_14/alert_tradeoff.svg)
- [metric_panels.svg](evidence/exathlon_partial_compare_2026_03_14/metric_panels.svg)

## 3. Results

| Model | PR-AUC | ROC-AUC | F1 | Event Recall | False Alerts | Mean Lead Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 0.0112 | 0.5433 | 0.0243 | 0.4211 | 590 | 6.75 |
| Logistic Regression | 0.0193 | 0.6734 | 0.0360 | 0.0526 | 47 | 3.00 |
| XGBoost | 0.0238 | 0.7669 | 0.0412 | 0.1053 | 41 | 3.50 |
| TCN | 0.0164 | 0.7372 | 0.0275 | 0.2105 | 186 | 5.00 |
| LSTM | 0.0228 | 0.7828 | 0.0435 | 0.6316 | 524 | 5.25 |
| Transformer | 0.0216 | 0.7513 | 0.0258 | 0.2632 | 289 | 6.00 |

### 3.1 Precision-recall curves

![Exathlon partial test precision-recall curves](evidence/exathlon_partial_compare_2026_03_14/test_pr_curve.svg)

### 3.2 Alert tradeoff

![Exathlon partial alert tradeoff](evidence/exathlon_partial_compare_2026_03_14/alert_tradeoff.svg)

### 3.3 Top-line comparison

![Exathlon partial metric panels](evidence/exathlon_partial_compare_2026_03_14/metric_panels.svg)

## 4. Interpretation

### 4.1 XGBoost remains the cleanest operational model

`XGBoost` is still the strongest model if the main goal is a usable alerting
tradeoff:

- best `PR-AUC`
- strong `ROC-AUC`
- low `false_alerts`
- non-trivial `event_recall`

In this run, it is the best model if we care about ranking quality and keeping
the alert stream under control.

### 4.2 LSTM becomes much more competitive on Exathlon

This is the most interesting difference from SMD.

On Exathlon partial:

- `LSTM` reaches the highest `event_recall = 0.6316`
- `LSTM` also reaches the highest `F1 = 0.0435`
- but it does so with `524` false alerts

Interpretation:

- the recurrent model is clearly capturing useful temporal signal on Exathlon
- but the operating point is too noisy to beat `XGBoost` as an alerting system

This is a stronger result for neural models than what we saw on SMD.

### 4.3 Transformer is useful, but not the winner

`Transformer` outperforms `TCN` on `PR-AUC` and `event_recall`, but it still
stays behind `XGBoost` on ranking quality and behind `LSTM` on recall.

Its current operating point is also much noisier than `XGBoost`.

### 4.4 TCN is viable, but middle-of-the-pack

`TCN` is no longer collapsing like it did on SMD, which is itself informative.
It achieves:

- `PR-AUC = 0.0164`
- `event_recall = 0.2105`

But it is still weaker than both `Transformer` and `LSTM` on this Exathlon
partial run.

### 4.5 Rule-based alerts are still too noisy

The rule baseline recovers many incidents, but at the cost of an unusably noisy
alert stream.

This again shows why event-level recall alone is not enough.

## 5. Main Takeaway

The Exathlon partial result changes the model story in an important way:

- on `SMD`, deep models did not beat the tuned tree baseline
- on `Exathlon partial`, deep models are more competitive, especially `LSTM`

The current conclusion is:

- `XGBoost` is still the safest main model for operational alerting
- `LSTM` is the strongest deep contender so far on Exathlon
- `Transformer` and `TCN` are useful comparisons, but not current winners

## 6. Limitations

- this is only `app1..6`, not the full Exathlon benchmark
- `app9` and `app10` are still being synced
- Exathlon requires zip compatibility work because some traces are stored as
  multipart zip archives
- the current preprocessing uses `15s` resampling and shared `PCA(64)` to keep
  the experiment tractable across all models

## 7. Files Produced

Config:

- [exathlon_partial_compare.yaml](../configs/exathlon_partial_compare.yaml)

Artifacts:

- `artifacts/exathlon_partial_compare_2026_03_14/baselines`
- `artifacts/exathlon_partial_compare_2026_03_14/tcn`
- `artifacts/exathlon_partial_compare_2026_03_14/lstm`
- `artifacts/exathlon_partial_compare_2026_03_14/transformer`
