# Exathlon Threshold Policy Follow-Up

Updated: 2026-03-14

## 1. Goal

The tuned Exathlon follow-up showed that `LSTM` at `W = 120`, `H = 20` had
surprisingly strong ranking metrics:

- `PR-AUC = 0.0543`
- `ROC-AUC = 0.7874`

But under the shared `false_alert_budget_100` threshold policy, it still had:

- `event_recall = 0.0455`
- `false_alerts = 4`

This suggested a specific hypothesis:

> the model may have learned useful ranking signal, but the threshold selection
> policy is pushing it into an overly conservative operating point.

## 2. Setup

Saved-prediction policy comparison config:

- [exathlon_saved_policy_compare.yaml](../configs/exathlon_saved_policy_compare.yaml)

Script:

- [run_saved_policy_compare.py](../scripts/run_saved_policy_compare.py)

Evidence:

- [summary.csv](../artifacts/sweeps/exathlon_saved_policy_compare_2026_03_14/summary.csv)
- [policy_tradeoff_grid.svg](evidence/exathlon_saved_policy_compare_2026_03_14/policy_tradeoff_grid.svg)
- [ranking_candidate_policy_sensitivity.svg](evidence/exathlon_saved_policy_compare_2026_03_14/ranking_candidate_policy_sensitivity.svg)

Policies compared:

- `f1`
- `precision_floor_001`
- `precision_floor_005`
- `false_alert_budget_20`
- `false_alert_budget_100`
- `false_alert_budget_300`

Runs compared:

- `xgboost_60_20`
- `lstm_60_20`
- `transformer_60_20`
- `xgboost_120_20`
- `lstm_120_20`
- `transformer_120_20`

## 3. Key Figure

![Threshold policy tradeoff across saved-prediction runs](evidence/exathlon_saved_policy_compare_2026_03_14/policy_tradeoff_grid.svg)

![Ranking-candidate policy sensitivity](evidence/exathlon_saved_policy_compare_2026_03_14/ranking_candidate_policy_sensitivity.svg)

## 4. Most Important Result

`LSTM` on the ranking-oriented Exathlon candidate is in fact **very sensitive**
to the threshold policy:

### `LSTM @ 120/20`

| Policy | Event Recall | F1 | False Alerts |
| --- | ---: | ---: | ---: |
| `f1` | 0.0455 | 0.0215 | 4 |
| `false_alert_budget_100` | 0.0455 | 0.0213 | 4 |
| `false_alert_budget_300` | 0.4091 | 0.0867 | 272 |

This is the clearest evidence so far that the model was not simply "bad".  
It was sitting at an overly conservative operating point under the earlier
shared threshold rule.

## 5. Comparison With XGBoost

### `XGBoost @ 120/20`

| Policy | Event Recall | F1 | False Alerts |
| --- | ---: | ---: | ---: |
| `f1` | 0.3182 | 0.0981 | 226 |
| `false_alert_budget_100` | 0.3636 | 0.1014 | 236 |
| `false_alert_budget_300` | 0.5000 | 0.1013 | 345 |

Interpretation:

- `XGBoost` is much more stable across threshold policies
- `LSTM` is much more policy-sensitive
- even after relaxing the threshold policy, `XGBoost` still has the better
  operational tradeoff overall

## 6. Other Models

### `LSTM @ 60/20`

This model stays weak under all tested threshold policies:

- best `event_recall = 0.0`
- best `f1 = 0.0`

So the threshold issue is not the main problem there. The `60/20` LSTM itself
is not strong enough.

### `Transformer @ 120/20`

The current Transformer also improves under a looser budget, but the tradeoff
is poor:

- `false_alert_budget_300 -> event_recall = 0.2273`
- `false_alerts = 941`

This is not operationally competitive.

### `Transformer @ 60/20`

The `60/20` Transformer remains weak and noisy:

- `false_alert_budget_300 -> event_recall = 0.08`
- `false_alerts = 254`

## 7. Main Takeaways

### 7.1 The ranking-oriented `LSTM` is better than the original thresholded result suggested

This is now well supported by evidence.

The model learned meaningful signal, but the previous shared threshold policy
hid most of that performance.

### 7.2 XGBoost is still the best current operational model

Even after giving `LSTM` a looser threshold policy:

- `XGBoost` remains better calibrated
- `XGBoost` remains better on top-line `F1`
- `XGBoost` remains the safer main submission model

### 7.3 The right next step is no longer “make the model bigger”

For Exathlon, the next highest-value experiment is:

1. keep `LSTM @ 120/20`
2. improve calibration / threshold selection
3. only then consider bigger architectures

That is a stronger engineering next step than immediately jumping to a larger
Transformer.
