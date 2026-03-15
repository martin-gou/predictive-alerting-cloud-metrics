# Experiment Findings Round 3: TCN vs XGBoost

Updated: 2026-03-12

## 1. Goal

This round tested whether the first TCN implementation can beat the strongest
XGBoost operating points found in the previous rounds.

Two candidate settings were selected:

1. a ranking-oriented candidate
2. a recall-oriented candidate

The purpose was not to do a wide deep-learning sweep yet. The purpose was to
check whether a modest sequence model already improves the most relevant
operating points.

## 2. Configurations Run

### Ranking-Oriented Candidate

Config:

- `configs/tcn_ranking_candidate.yaml`

Setup:

- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`
- threshold policy: `false_alert_budget_100`

Output:

- `artifacts/tcn_ranking_candidate_2026_03_12/`

### Recall-Oriented Candidate

Config:

- `configs/tcn_recall_candidate.yaml`

Setup:

- `window_size = 30`
- `horizon = 5`
- `stride = 10`
- `negative_ratio_train = 5`
- threshold policy: `precision_floor_005`

Output:

- `artifacts/tcn_recall_candidate_2026_03_12/`

## 3. Results

### 3.1 Ranking-Oriented Comparison

XGBoost baseline under the chosen threshold policy:

- `PR-AUC = 0.0166`
- `ROC-AUC = 0.5939`
- `precision = 0.0811`
- `recall = 0.0403`
- `F1 = 0.0538`
- `event_recall = 0.0400`
- `false_alerts = 45`

TCN result:

- `PR-AUC = 0.0055`
- `ROC-AUC = 0.5189`
- `precision = 0.0018`
- `recall = 0.0134`
- `F1 = 0.0031`
- `event_recall = 0.0133`
- `false_alerts = 566`

Interpretation:

- the current TCN is clearly worse than XGBoost on both ranking quality and
  alert quality
- it is much noisier and does not recover more incidents

### 3.2 Recall-Oriented Comparison

XGBoost baseline under the chosen threshold policy:

- `PR-AUC = 0.0106`
- `ROC-AUC = 0.6057`
- `precision = 0.0417`
- `recall = 0.0526`
- `F1 = 0.0465`
- `event_recall = 0.0526`
- `false_alerts = 46`

TCN result:

- `PR-AUC = 0.0041`
- `ROC-AUC = 0.6070`
- `precision = 0.0057`
- `recall = 0.1053`
- `F1 = 0.0108`
- `event_recall = 0.1053`
- `false_alerts = 699`

Interpretation:

- the TCN finds more incidents in this configuration
- but it does so with an unusably noisy alert stream
- in practical terms, this does not beat the tuned XGBoost operating point

## 4. Main Takeaways

### 4.1 XGBoost is still the best main model

At the current stage of the project:

- XGBoost is the strongest overall model
- it gives the cleanest tradeoff between quality and operational usability
- it should remain the primary model for the current report and repository

### 4.2 The first TCN is a valid comparison, but not the winner

This is still a useful result:

- it shows that deep sequence modeling is not automatically better here
- it supports a more credible project story because the comparison is honest
- it gives concrete evidence that the dataset size, label design, and alerting
  objective favor a stronger tabular baseline right now

### 4.3 Threshold policy matters even for deep models

The recall-oriented TCN used `precision_floor_005`, but test precision still
fell to `0.0057`.

Interpretation:

- validation-time threshold constraints do not guarantee the same behavior on
  test data
- threshold transfer is itself an important operational limitation to discuss

### 4.4 TCN needs a different training recipe if it is to stay in scope

The current TCN uses:

- weighted BCE
- standard batching
- a small causal convolution stack

If deep modeling remains in scope, the next meaningful improvements would be:

- balanced mini-batch sampling
- focal loss
- stronger regularization and calibration
- threshold search directly on event-level objectives

## 5. Updated Recommendation

For the internship project, the strongest current story is:

1. use XGBoost as the main model
2. keep TCN as the deep-learning comparison
3. explicitly report that TCN did not beat the tuned classical baseline
4. explain why the simpler model currently fits the data and alerting objective
   better

This is a strong outcome, not a weak one.

## 6. What To Do Next

### Option A: Best submission path

Prioritize:

- XGBoost main experiments
- threshold analysis
- error analysis
- visualizations
- serving and alerting demo

Reason:

- this gives the strongest end-to-end project with the highest completion
  probability

### Option B: Continue deep-model research

Only do this if there is extra time.

Recommended follow-up experiments:

- TCN with balanced sampling
- TCN with focal loss
- TCN on `stride = 5` recall-oriented settings
- event-level threshold tuning for TCN specifically

## 7. Files Produced

- `artifacts/tcn_ranking_candidate_2026_03_12/metrics.json`
- `artifacts/tcn_ranking_candidate_2026_03_12/model.pt`
- `artifacts/tcn_recall_candidate_2026_03_12/metrics.json`
- `artifacts/tcn_recall_candidate_2026_03_12/model.pt`
