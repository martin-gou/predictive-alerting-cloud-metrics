# Incident Forecasting on SMD

## 1. Objective

The task is to predict whether an incident will occur within the next `H` time
steps from the previous `W` time steps of one or more metrics. I implemented
the task as a supervised sliding-window forecasting problem on the public
Server Machine Dataset (SMD), trained several baseline and sequence models, and
evaluated them under a shared alerting policy.

This report focuses on the core requirements from the JetBrains internship
task:

- problem formulation
- model selection
- training setup
- evaluation setup
- analysis of results

The full same-condition comparison in this report was run on `SMD` only.
`Exathlon` is now covered in a separate follow-up report:
[EXATHLON_MODEL_COMPARISON_2026_03_14.md](./EXATHLON_MODEL_COMPARISON_2026_03_14.md).

## 2. Dataset

Dataset: `SMD` (Server Machine Dataset)

- 28 machines
- 38 metrics per machine
- train and test splits provided per machine
- anomaly labels provided for the test portion

SMD is not originally packaged as an incident-forecasting benchmark. It is an
anomaly detection benchmark. To make it match the task, I converted anomaly
labels into incident intervals and then predicted future incident starts from
past windows.

For the shared comparison run in this report, the prepared dataset produced:

- `train_windows = 13,597`
- `val_windows = 26,371`
- `test_windows = 26,400`
- `train_incidents = 160`
- `val_incidents = 87`
- `test_incidents = 75`

The task is highly imbalanced. The positive rate on the test split is only
`0.56%`, so operational metrics matter more than plain accuracy.

## 3. Problem Formulation

### 3.1 Sliding-window setup

I define one training example as:

- input: the previous `W` time steps of all metrics
- target: whether an `incident start` happens within the next `H` steps

The final shared comparison uses:

- `window_size W = 60`
- `forecast horizon H = 10`
- `stride = 5`

This choice came from earlier sweeps over `W`, `H`, `stride`, and negative
sampling ratio.

### 3.1.1 Time-scale interpretation

`SMD` observations are spaced `1 minute` apart, so the shared SMD comparison
corresponds to the following real time spans:

| Dataset | Sampling Interval | Window `W` | Horizon `H` | Stride | Real-Time Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| SMD | 1 min | 60 | 10 | 5 | use the previous `60 min` to predict incidents in the next `10 min`, refreshing every `5 min` |
| Exathlon | 15 sec | 60 | 10 | 5 | use the previous `15 min` to predict incidents in the next `2.5 min`, refreshing every `75 sec` |

### 3.2 Label definition

The raw SMD anomaly labels are pointwise labels on the test segment. I convert
them into incident intervals, merge nearby anomalous points with a small
`merge_gap`, and then label each window positive if the next `H` steps contain
an incident start.

I also drop windows that already overlap an ongoing incident. This is
important. Without this step, the task becomes "detect the current anomaly"
instead of "forecast the next incident."

### 3.3 Chronological split

I use chronological splitting:

- `60%` train
- `20%` validation
- `20%` test

This avoids leakage from future observations into earlier training examples.

## 4. Models Compared

I compared six models under the same SMD setup.

### 4.1 Non-neural baselines

- `Rule-Based`: simple anomaly score from per-window statistics
- `Logistic Regression`: linear baseline on handcrafted window features
- `XGBoost`: gradient-boosted decision trees on handcrafted window features

The handcrafted feature set includes summary statistics over each window, such
as mean, standard deviation, min, max, and trend-like summaries.

### 4.2 Neural sequence models

- `TCN`: temporal convolutional network over raw `W x D` windows
- `LSTM`: recurrent sequence model over raw `W x D` windows
- `Transformer`: encoder-only attention model with positional encoding

I intentionally included both classical and neural models. The goal was not to
assume that a more complex model must win, but to test that claim under the
same alerting objective.

## 5. Training Setup

All models in the final comparison were run under the same data construction
and evaluation conditions:

- `W = 60`
- `H = 10`
- `stride = 5`
- `negative_ratio_train = 5`
- windows overlapping ongoing incidents removed
- shared validation split for threshold selection

Training details:

- `Logistic Regression`: `max_iter = 1000`, `C = 1.0`
- `XGBoost`: `300` trees, `max_depth = 6`, `learning_rate = 0.05`,
  `subsample = 0.8`, `colsample_bytree = 0.8`
- `TCN`: channels `[32, 32, 32]`, kernel size `3`, dropout `0.1`
- `LSTM`: hidden size `64`, `2` layers, dropout `0.1`
- `Transformer`: `d_model = 64`, `4` heads, `2` encoder layers,
  feedforward dimension `128`, dropout `0.1`

The deep models were trained with:

- batch size `256`
- Adam optimizer
- learning rate `1e-3`
- weight decay `1e-4`
- early stopping with patience `3`

## 6. Evaluation Setup

### 6.1 Ranking metrics

I report:

- `PR-AUC`
- `ROC-AUC`
- `precision`
- `recall`
- `F1`

`PR-AUC` is the main ranking metric because the task is highly imbalanced.
`ROC-AUC` is included for completeness but is not the main decision metric.

### 6.2 Alerting metrics

This project is closer to incident alerting than to pure offline
classification, so I also report:

- `event_recall`: fraction of true incidents that receive at least one alert in
  the valid lead window
- `false_alerts`
- `total_alerts`
- `mean_lead_time`
- `median_lead_time`

### 6.3 Shared threshold policy

All models use the same threshold selection policy on validation:

- threshold policy: `false_alert_budget`
- maximum false alerts on validation: `100`
- cooldown: `10` steps

This makes the comparison fairer than letting each model use a different ad
hoc decision rule.

## 7. Same-Condition Comparison on SMD

Raw evidence files for this section:

- [all_model_metrics.csv](evidence/model_comparison_2026_03_14/all_model_metrics.csv)
- [test_pr_curve.svg](evidence/model_comparison_2026_03_14/test_pr_curve.svg)
- [alert_tradeoff.svg](evidence/model_comparison_2026_03_14/alert_tradeoff.svg)
- [metric_panels.svg](evidence/model_comparison_2026_03_14/metric_panels.svg)

### 7.1 Numerical results

| Model | PR-AUC | ROC-AUC | F1 | Event Recall | False Alerts | Mean Lead Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 0.0047 | 0.4443 | 0.0000 | 0.0000 | 0 | - |
| Logistic Regression | 0.0044 | 0.4135 | 0.0000 | 0.0000 | 274 | - |
| XGBoost | 0.0166 | 0.5939 | 0.0538 | 0.0400 | 45 | 6.0 |
| TCN | 0.0055 | 0.5189 | 0.0031 | 0.0133 | 566 | 1.0 |
| LSTM | 0.0055 | 0.5009 | 0.0000 | 0.0000 | 107 | - |
| Transformer | 0.0073 | 0.5164 | 0.0000 | 0.0000 | 115 | - |

### 7.2 Precision-recall curves

![SMD test precision-recall curves](evidence/model_comparison_2026_03_14/test_pr_curve.svg)

Interpretation:

- `XGBoost` is clearly the strongest ranking model on this dataset and label
  definition.
- `Transformer` is the best of the neural models on PR-AUC, but it is still
  well below `XGBoost`.
- `LSTM` and `TCN` do not improve ranking quality relative to the tuned tree
  baseline.

### 7.3 Operational tradeoff

![Operational tradeoff between false alerts and event recall](evidence/model_comparison_2026_03_14/alert_tradeoff.svg)

Interpretation:

- `XGBoost` gives the best operational tradeoff in this comparison.
- `TCN` recovers some incidents, but the alert stream is extremely noisy.
- `LSTM` and `Transformer` stay closer to the alert budget, but their selected
  operating points do not recover any incidents on the test split.

### 7.4 Top-line metrics

![Top-line metrics across all models](evidence/model_comparison_2026_03_14/metric_panels.svg)

Interpretation:

- `XGBoost` is the only model that is strong on all three top-line metrics:
  ranking quality, thresholded F1, and event recovery.
- `Transformer` shows some promise as a ranking model, but that ranking quality
  did not translate into a useful thresholded alerting result in this first
  run.
- `TCN` is the only neural model that recovers non-zero incidents here, but it
  does so with far too many false alerts.

## 8. Main Findings

### 8.1 XGBoost is the current winner

Under the shared `W=60`, `H=10`, `stride=5`, `negative_ratio=5`,
`false_alert_budget_100` setup, `XGBoost` is the strongest overall model.

Why:

- best `PR-AUC`
- best `F1`
- best `event_recall`
- much lower false-alert count than `TCN`
- longer useful lead time than the neural models that triggered any incidents

This is a strong result for the project. It shows that a carefully tuned
classical model can outperform more complex deep sequence models on this task.

### 8.2 Transformer and LSTM do not beat the tree baseline yet

Adding `LSTM` and `Transformer` was still useful. It answers an important
question directly instead of assuming the answer.

What the first comparison shows:

- `Transformer` improved over `TCN` and `LSTM` on ranking quality
- `LSTM` and `Transformer` stayed much cleaner than `TCN` on false alerts
- neither produced a useful thresholded operating point on the test split in
  this first configuration

This suggests that the gap is not only about representation power. It is also
about data size, label sparsity, calibration, and threshold transfer from
validation to test.

### 8.3 TCN exposes the alerting tradeoff clearly

`TCN` is a good example of why event-level evaluation matters.

If I only looked at raw sequence modeling capability, I might believe that a
deep temporal model should help. But the real alerting objective asks a harder
question:

- can the model recover incidents early enough
- without flooding operators with false alerts

On that objective, the current `TCN` is not competitive.

### 8.4 Thresholding matters as much as architecture

The same model can look very different depending on how its alert threshold is
selected. In this project, threshold policy is not a cosmetic post-processing
step. It is part of the system design.

This is especially visible for `Transformer`:

- reasonable ranking score
- but poor threshold transfer under the chosen alert-budget policy

That is a practical lesson for real alerting systems.

## 9. Limitations

- The experiments in this report are only on `SMD`.
- `SMD` is adapted from anomaly labels to incident-start forecasting, so the
  labels are not as clean as a native forecasting benchmark.
- `LSTM` and `Transformer` were not given large hyperparameter sweeps yet.
- The threshold policy is shared and fixed; model-specific calibration could
  improve some neural models.
- This report focuses on the core ML task and not yet on deployment,
  monitoring, or alert delivery.

## 10. Next Steps

The most reasonable next steps are:

1. Keep `XGBoost` as the main model in the repository.
2. Keep `TCN`, `LSTM`, and `Transformer` as comparison models.
3. Add error analysis and a few incident-level case studies.
4. Use `Exathlon` as a stronger second benchmark rather than only scaling up
   the same `SMD` neural models. A follow-up ablation with much larger
   `LSTM/Transformer` variants did not close the gap to `XGBoost`; see
   [NEURAL_ABLATION_2026_03_14.md](NEURAL_ABLATION_2026_03_14.md).
5. Repeat the same pipeline on `Exathlon` for a more realistic second
   benchmark.
6. Only after the core ML report is stable, add serving and monitoring
   components.

## 11. Reproducibility

Shared comparison config:

- [configs/smd_model_comparison.yaml](../configs/smd_model_comparison.yaml)

Commands used:

```bash
.venv/bin/python scripts/train_baselines.py --config configs/smd_model_comparison.yaml --output-subdir model_comparison_2026_03_14/baselines
.venv/bin/python scripts/train_tcn.py --config configs/smd_model_comparison.yaml
.venv/bin/python scripts/train_lstm.py --config configs/smd_model_comparison.yaml
.venv/bin/python scripts/train_transformer.py --config configs/smd_model_comparison.yaml
.venv/bin/python scripts/render_model_comparison_evidence.py
```

Primary output directories:

- `artifacts/model_comparison_2026_03_14/baselines`
- `artifacts/model_comparison_2026_03_14/tcn`
- `artifacts/model_comparison_2026_03_14/lstm`
- `artifacts/model_comparison_2026_03_14/transformer`

## 12. Conclusion

The main conclusion is straightforward:

`XGBoost` is the best current model on SMD for this incident-forecasting setup,
while `TCN`, `LSTM`, and `Transformer` provide useful deep-learning comparisons
but do not beat the tuned tree baseline in the first same-condition study.
