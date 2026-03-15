# Exathlon Neural Follow-Up on Tuned Time Scales

Updated: 2026-03-14

## 1. Goal

After the Exathlon `W/H` sweep, I reran the neural models on the two most
promising Exathlon-specific settings:

- recall-oriented candidate: `W = 60`, `H = 20`
- ranking-oriented candidate: `W = 120`, `H = 20`

The goal was to answer a focused question:

> Were `LSTM` and `Transformer` underperforming mainly because Exathlon had been
> evaluated under the SMD-derived `60/10` setting?

## 2. Configs Used

- [exathlon_recall_candidate.yaml](../configs/exathlon_recall_candidate.yaml)
- [exathlon_ranking_candidate.yaml](../configs/exathlon_ranking_candidate.yaml)

Both runs keep the same model hyperparameters and alerting policy as the main
Exathlon comparison. Only the forecasting time scale changes.

## 3. Recall-Oriented Candidate: `W = 60`, `H = 20`

Raw evidence:

- [all_model_metrics.csv](evidence/exathlon_recall_candidate_2026_03_14/all_model_metrics.csv)
- [test_pr_curve.svg](evidence/exathlon_recall_candidate_2026_03_14/test_pr_curve.svg)
- [alert_tradeoff.svg](evidence/exathlon_recall_candidate_2026_03_14/alert_tradeoff.svg)
- [metric_panels.svg](evidence/exathlon_recall_candidate_2026_03_14/metric_panels.svg)

| Model | PR-AUC | ROC-AUC | F1 | Event Recall | False Alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 0.0299 | 0.5741 | 0.0225 | 0.1200 | 497 |
| Logistic Regression | 0.0138 | 0.4658 | 0.0198 | 0.2000 | 912 |
| XGBoost | 0.0539 | 0.8206 | 0.1005 | 0.4400 | 283 |
| LSTM | 0.0157 | 0.5327 | 0.0000 | 0.0000 | 11 |
| Transformer | 0.0250 | 0.6151 | 0.0367 | 0.0400 | 6 |

### 3.1 Figures

![Exathlon 60/20 precision-recall curves](evidence/exathlon_recall_candidate_2026_03_14/test_pr_curve.svg)

![Exathlon 60/20 alert tradeoff](evidence/exathlon_recall_candidate_2026_03_14/alert_tradeoff.svg)

![Exathlon 60/20 top-line metrics](evidence/exathlon_recall_candidate_2026_03_14/metric_panels.svg)

### 3.2 Interpretation

- `XGBoost` remains the clear winner on this recall-oriented Exathlon setting.
- `Transformer` improves slightly over its earlier `60/10` Exathlon run on
  `PR-AUC`, but it is still far below `XGBoost`.
- `LSTM` does not improve here. It becomes extremely conservative and recovers
  no incidents under the shared threshold policy.

## 4. Ranking-Oriented Candidate: `W = 120`, `H = 20`

Raw evidence:

- [all_model_metrics.csv](evidence/exathlon_ranking_candidate_2026_03_14/all_model_metrics.csv)
- [test_pr_curve.svg](evidence/exathlon_ranking_candidate_2026_03_14/test_pr_curve.svg)
- [alert_tradeoff.svg](evidence/exathlon_ranking_candidate_2026_03_14/alert_tradeoff.svg)
- [metric_panels.svg](evidence/exathlon_ranking_candidate_2026_03_14/metric_panels.svg)

| Model | PR-AUC | ROC-AUC | F1 | Event Recall | False Alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 0.0329 | 0.5555 | 0.0237 | 0.1364 | 473 |
| Logistic Regression | 0.0186 | 0.6084 | 0.0339 | 0.4091 | 977 |
| XGBoost | 0.0663 | 0.8726 | 0.1014 | 0.3636 | 236 |
| LSTM | 0.0543 | 0.7874 | 0.0213 | 0.0455 | 4 |
| Transformer | 0.0132 | 0.4857 | 0.0044 | 0.0455 | 213 |

### 4.1 Figures

![Exathlon 120/20 precision-recall curves](evidence/exathlon_ranking_candidate_2026_03_14/test_pr_curve.svg)

![Exathlon 120/20 alert tradeoff](evidence/exathlon_ranking_candidate_2026_03_14/alert_tradeoff.svg)

![Exathlon 120/20 top-line metrics](evidence/exathlon_ranking_candidate_2026_03_14/metric_panels.svg)

### 4.2 Interpretation

- `XGBoost` is still the strongest overall model.
- `LSTM` improves a lot on ranking quality here:
  - `PR-AUC = 0.0543`
  - `ROC-AUC = 0.7874`
- That is the first Exathlon result where a neural model gets genuinely close to
  `XGBoost` on ranking metrics.
- But the thresholded alerting result is still weak:
  - `event_recall = 0.0455`
  - `false_alerts = 4`

This strongly suggests that the current limitation is no longer just
representation learning. It is also a calibration and threshold-selection
problem.

## 5. Main Takeaways

### 5.1 The earlier `60/10` Exathlon comparison was not the full story

That concern was valid.

Changing the Exathlon time scale does matter, especially for `LSTM`.

### 5.2 XGBoost still wins operationally

Even on better Exathlon-specific time scales:

- `XGBoost` keeps the best `PR-AUC`
- `XGBoost` keeps the best `F1`
- `XGBoost` keeps much higher `event_recall`

So the main project conclusion still stands.

### 5.3 LSTM is more competitive than the old Exathlon report suggested

The most important update is not about `Transformer`. It is about `LSTM`.

On `120/20`, `LSTM` is no longer obviously weak:

- it learns useful ranking signal
- it stays extremely conservative under the current threshold policy

That makes `LSTM` a stronger follow-up candidate than `TCN` or the current
Transformer on Exathlon.

### 5.4 Transformer does not benefit in the same way

The current encoder-only `Transformer` still does not become competitive on the
tuned Exathlon settings.

Its best tuned result here is still well behind both `XGBoost` and tuned
`LSTM`.

## 6. Best Next Step

The best next experiment is now very specific:

1. keep `W = 120`, `H = 20`
2. keep `LSTM`
3. compare threshold policies more carefully
4. optionally add balanced sampling or focal loss

That would test whether the remaining gap is mostly a thresholding issue rather
than a pure modeling issue.

This threshold-policy follow-up has now been run here:

- [EXATHLON_POLICY_FOLLOWUP_2026_03_14.md](./EXATHLON_POLICY_FOLLOWUP_2026_03_14.md)
