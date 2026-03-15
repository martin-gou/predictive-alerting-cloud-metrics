# Exathlon Window-Horizon Sweep

## 1. Scope

This note documents the first Exathlon-specific search over the forecasting
window size `W` and forecast horizon `H`.

Why this matters:

- the first full Exathlon comparison reused the `SMD` shared setting
  `W = 60`, `H = 10`
- that was useful for apples-to-apples comparison across datasets
- but it did **not** prove that `60/10` is the best Exathlon time scale

This sweep checks that directly.

## 2. Setup

Base config:

- [exathlon_model_comparison.yaml](../configs/exathlon_model_comparison.yaml)

Sweep config:

- [exathlon_wh_sweep.yaml](../configs/exathlon_wh_sweep.yaml)

Grid:

- `window_size in {30, 60, 120}`
- `horizon in {5, 10, 20}`
- `stride = 5`
- `negative_ratio_train = 5`

Models evaluated per run:

- `Rule-Based`
- `Logistic Regression`
- `XGBoost`

Primary analysis target:

- `XGBoost`, because it is the strongest baseline and the current main model on
  both `SMD` and `Exathlon`

Time-scale interpretation on Exathlon (`15s` sampling):

| `W` | History Span | `H` | Forecast Span |
| ---: | ---: | ---: | ---: |
| 30 | 7.5 min | 5 | 1.25 min |
| 60 | 15 min | 10 | 2.5 min |
| 120 | 30 min | 20 | 5 min |

Raw evidence:

- [summary.csv](../artifacts/sweeps/exathlon_wh_grid_2026_03_14/summary.csv)
- [best_runs.json](../artifacts/sweeps/exathlon_wh_grid_2026_03_14/best_runs.json)
- [aggregate_metrics.csv](evidence/exathlon_wh_grid_2026_03_14/aggregate_metrics.csv)
- [pr_auc_distribution.svg](evidence/exathlon_wh_grid_2026_03_14/pr_auc_distribution.svg)
- [alert_tradeoff_scatter.svg](evidence/exathlon_wh_grid_2026_03_14/alert_tradeoff_scatter.svg)

## 3. XGBoost Results Across `W/H`

| `W` | `H` | PR-AUC | F1 | Event Recall | False Alerts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 5 | 0.0134 | 0.0280 | 0.2308 | 355 |
| 30 | 10 | 0.0248 | 0.0579 | 0.2692 | 208 |
| 30 | 20 | 0.0429 | 0.0793 | 0.3462 | 301 |
| 60 | 5 | 0.0121 | 0.0213 | 0.2000 | 264 |
| 60 | 10 | 0.0273 | 0.0377 | 0.3200 | 376 |
| 60 | 20 | 0.0539 | 0.1005 | 0.4400 | 283 |
| 120 | 5 | 0.0642 | 0.0330 | 0.3182 | 349 |
| 120 | 10 | 0.0473 | 0.0621 | 0.4091 | 240 |
| 120 | 20 | 0.0663 | 0.1014 | 0.3636 | 236 |

## 4. Best Configurations Found

### Best XGBoost PR-AUC

- `window_size = 120`
- `horizon = 20`
- `stride = 5`

Metrics:

- `PR-AUC = 0.0663`
- `F1 = 0.1014`
- `event_recall = 0.3636`
- `false_alerts = 236`

Interpretation:

- this is the strongest ranking-oriented Exathlon baseline in the sweep
- it also remains operationally reasonable, not just probabilistically strong

### Best XGBoost Event Recall

- `window_size = 60`
- `horizon = 20`
- `stride = 5`

Metrics:

- `PR-AUC = 0.0539`
- `F1 = 0.1005`
- `event_recall = 0.4400`
- `false_alerts = 283`

Interpretation:

- this is the best early-warning configuration in the sweep
- it slightly gives up ranking quality in exchange for the highest incident
  coverage

### Lowest XGBoost False Alerts

- `window_size = 30`
- `horizon = 10`
- `stride = 5`

Metrics:

- `PR-AUC = 0.0248`
- `F1 = 0.0579`
- `event_recall = 0.2692`
- `false_alerts = 208`

Interpretation:

- among the tested Exathlon settings, this is the cleanest XGBoost operating
  point
- it is materially better than the default `60/10` setting on false alerts

## 5. Main Findings

### 5.1 Exathlon clearly prefers longer horizons than the initial shared setup

For every tested window size, `H = 20` is either the best or near-best setting
for XGBoost.

This is the most important finding from the sweep.

It means the initial shared Exathlon setting `W = 60`, `H = 10` was useful for
cross-dataset comparison, but it was not Exathlon-optimal.

### 5.2 The current Exathlon default comparison underestimates what XGBoost can do

Default shared comparison:

- `W = 60`, `H = 10`
- `PR-AUC = 0.0273`
- `event_recall = 0.3200`

Best Exathlon-specific sweep result:

- `W = 120`, `H = 20`
- `PR-AUC = 0.0663`
- `event_recall = 0.3636`

Best Exathlon-specific recall result:

- `W = 60`, `H = 20`
- `event_recall = 0.4400`

So the answer is clear: tuning the time scale on Exathlon matters a lot.

### 5.3 The best window depends on whether ranking or recall matters more

There is no single winner under every objective:

- if we care most about `PR-AUC`, `120/20` is best
- if we care most about `event_recall`, `60/20` is best
- if we care most about lower false alerts, `30/10` is best

This is exactly why the project should report both ranking metrics and
alert-level metrics.

### 5.4 Short horizons are consistently weaker on Exathlon

`H = 5` underperforms almost everywhere compared with `H = 20`.

Interpretation:

- Exathlon incidents appear to benefit from a wider forecasting target
- very short horizons make the task too brittle for the current supervised
  setup

## 6. Aggregate Baseline Pattern

Across all 9 runs, the average metrics are:

| Model | Mean PR-AUC | Mean F1 | Mean Event Recall | Mean False Alerts |
| --- | ---: | ---: | ---: | ---: |
| Rule-Based | 0.0214 | 0.0135 | 0.0869 | 498.4 |
| Logistic Regression | 0.0097 | 0.0145 | 0.1996 | 881.3 |
| XGBoost | 0.0391 | 0.0579 | 0.3219 | 290.2 |

So the sweep reinforces the same baseline story:

- `XGBoost` remains the baseline to beat on Exathlon
- `Logistic Regression` can recover incidents but is too noisy
- rule-based alerts are still too weak and too noisy for this task

## 7. Figures

### 7.1 PR-AUC distribution across the sweep

![Exathlon W/H sweep PR-AUC distribution](evidence/exathlon_wh_grid_2026_03_14/pr_auc_distribution.svg)

### 7.2 Alert tradeoff across the sweep

![Exathlon W/H sweep alert tradeoff](evidence/exathlon_wh_grid_2026_03_14/alert_tradeoff_scatter.svg)

## 8. Implication for Next Experiments

The next fair comparison on Exathlon should no longer default to `60/10`.

Instead:

- use `60/20` for recall-oriented follow-up
- use `120/20` for ranking-oriented follow-up
- then rerun `LSTM` and `Transformer` on one or both of those settings

That will answer a more meaningful question than only comparing neural models
under the SMD-derived `60/10` configuration.

This follow-up has now been run and documented here:

- [EXATHLON_NEURAL_FOLLOWUP_2026_03_14.md](./EXATHLON_NEURAL_FOLLOWUP_2026_03_14.md)
