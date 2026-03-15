# Experiment Findings and Next Plan

Updated: 2026-03-12

## 1. What Was Run

This note records the first focused baseline sweep on the full SMD setup after
the initial pipeline became runnable.

Files involved:

- base config: `configs/smd.yaml`
- sweep config: `configs/smd_sweep.yaml`
- runner: `scripts/run_baseline_sweep.py`
- output directory: `artifacts/sweeps/baseline_grid_2026_03_12/`

Sweep grid:

- `window_size in {30, 60, 120}`
- `horizon in {5, 10}`
- `stride = 5`
- `negative_ratio_train in {3, 5}`

Number of runs:

- 12

Models evaluated per run:

- rule-based baseline
- Logistic Regression
- XGBoost

Primary focus for analysis:

- XGBoost, because it is currently the strongest classical model and the best
  candidate for fast iteration during experiment tuning

## 1.1 Evidence Artifacts

Reference baseline comparison artifacts:

- raw metrics table: `artifacts/baselines/model_metrics.csv`
- raw test predictions:
  - `artifacts/baselines/predictions/rule_based_test.csv`
  - `artifacts/baselines/predictions/logistic_regression_test.csv`
  - `artifacts/baselines/predictions/xgboost_test.csv`
- precision-recall figure: `docs/evidence/baselines_default/test_pr_curve.svg`
- alert tradeoff figure: `docs/evidence/baselines_default/alert_tradeoff.svg`

First-round sweep evidence:

- aggregate metric table: `docs/evidence/baseline_grid_2026_03_12/aggregate_metrics.csv`
- PR-AUC distribution figure: `docs/evidence/baseline_grid_2026_03_12/pr_auc_distribution.svg`
- alert tradeoff scatter: `docs/evidence/baseline_grid_2026_03_12/alert_tradeoff_scatter.svg`

## 2. Best Configurations Found

### Best XGBoost PR-AUC

- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`

Metrics:

- `PR-AUC = 0.0166`
- `ROC-AUC = 0.5939`
- `F1 = 0.0217`
- `event_recall = 0.0031`
- `false_alerts = 22`

Interpretation:

- This is the best probabilistic ranking configuration among the tested XGBoost
  runs.
- It is not the best operational early-warning configuration.

### Best XGBoost Event Recall

- `window_size = 30`
- `horizon = 5`
- `stride = 5`
- `negative_ratio_train = 5`

Metrics:

- `PR-AUC = 0.0151`
- `ROC-AUC = 0.5844`
- `F1 = 0.0580`
- `event_recall = 0.0153`
- `false_alerts = 92`

Interpretation:

- This is the best early-warning setup among the tested XGBoost runs.
- It trades more false alerts for better incident coverage.

### Lowest XGBoost False Alerts

- `window_size = 120`
- `horizon = 5`
- `stride = 5`
- `negative_ratio_train = 5`

Metrics:

- `PR-AUC = 0.0056`
- `ROC-AUC = 0.5902`
- `F1 = 0.0000`
- `event_recall = 0.0000`
- `false_alerts = 0`

Interpretation:

- This is operationally too conservative.
- It effectively gives up on detecting incidents.

## 3. Main Findings

### 3.1 XGBoost is still the baseline to beat

Evidence:

- on the reference full-SMD baseline run, `artifacts/baselines/model_metrics.csv`
  shows the highest `PR-AUC` and `F1` among the learned models for XGBoost
- across the first-round sweep, `docs/evidence/baseline_grid_2026_03_12/aggregate_metrics.csv`
  shows the highest mean `PR-AUC` for XGBoost
- `docs/evidence/baseline_grid_2026_03_12/pr_auc_distribution.svg` visualizes
  the same trend across all 12 runs

Interpretation:

- across the current full-SMD runs, XGBoost is the strongest learned baseline
  on ranking quality
- this does not mean it dominates every operational metric under every threshold
  policy, but it is the strongest current default baseline

- future parameter tuning should use XGBoost as the fast iteration model
- rule-based and Logistic Regression should be kept for benchmarking, not for
  optimization

### 3.2 ROC-AUC is not a reliable optimization target here

The best XGBoost `ROC-AUC` in the sweep came from:

- `window_size = 120`
- `horizon = 5`
- `negative_ratio_train = 3`

That run had:

- `ROC-AUC = 0.6171`
- `event_recall = 0.0000`

Interpretation:

- a configuration can look better under ROC-AUC while being useless for actual
  incident alerting
- for this project, `PR-AUC`, `F1`, event recall, and false alerts are much
  better optimization targets than ROC-AUC alone

### 3.3 Shorter windows help recall

Average XGBoost event recall by `window_size`:

- `30 -> 0.00688`
- `60 -> 0.00306`
- `120 -> 0.00153`

Interpretation:

- shorter windows appear better for incident responsiveness
- longer windows reduce alert activity but may blur short pre-incident patterns

### 3.4 Longer horizons help ranking, but not necessarily alert usefulness

Average XGBoost `PR-AUC` by `horizon`:

- `5 -> 0.00830`
- `10 -> 0.01308`

Average XGBoost event recall by `horizon`:

- `5 -> 0.00408`
- `10 -> 0.00357`

Interpretation:

- increasing the horizon makes the classification target easier to rank
- the operational alerting benefit is less clear
- this reinforces the need to report both probabilistic and event-level metrics

### 3.5 More negative samples in training improved XGBoost in this sweep

Average XGBoost metrics by `negative_ratio_train`:

- `3 -> PR-AUC 0.00982, event_recall 0.00204, false_alerts 46.33`
- `5 -> PR-AUC 0.01157, event_recall 0.00561, false_alerts 58.83`

Interpretation:

- raising `negative_ratio_train` from `3` to `5` improved ranking quality and
  event recall in this sweep
- it also increased false alerts somewhat
- for now, `5` looks like the better direction

### 3.6 Current operating point is still too weak for deployment

Even the best current runs have very low event recall.

Interpretation:

- the pipeline is now technically sound
- the modeling and thresholding story still needs substantial improvement before
  any live alerting demo is meaningful

This is an important finding, not a failure:

- it tells us the next effort should go into experiment quality and threshold
  policy, not infrastructure

## 4. Current Recommendation

For the next tuning round, narrow the search to these two candidate directions:

### Candidate A: ranking-oriented

- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`

Use case:

- strongest candidate if the goal is to improve the model's probability ranking
  quality

### Candidate B: alert-oriented

- `window_size = 30`
- `horizon = 5`
- `stride = 5`
- `negative_ratio_train = 5`

Use case:

- strongest candidate if the goal is early warning with better incident
  coverage

## 5. Next Experiment Plan

### Phase 1: Local refinement around promising regions

Run a second focused sweep only around:

- `window_size in {30, 60}`
- `horizon in {5, 10}`
- `stride in {1, 5, 10}`
- `negative_ratio_train = 5`

Goal:

- determine whether `stride` is suppressing useful pre-incident signals

### Phase 2: Threshold policy comparison

Compare threshold selection policies:

- maximize validation `F1`
- enforce a precision floor
- enforce a false-alert budget

Goal:

- see whether operational metrics can improve without changing the underlying
  model

### Phase 3: TCN on the top two baseline configurations

Train TCN on:

- Candidate A
- Candidate B

Goal:

- check whether a sequence model can recover recall that tabular baselines miss

### Phase 4: Error analysis

For the best configuration from Phase 3, inspect:

- which incidents get no alert at all
- whether missed incidents are short or late-forming
- whether false alerts cluster before real incidents

Goal:

- decide whether to revise labeling, not just model choice

## 6. Practical Implications for the Project

The current results justify this project direction:

- the benchmark adaptation is working
- the evaluation framework is exposing meaningful tradeoffs
- the problem is non-trivial enough to discuss design decisions honestly in an
  interview

The current results do **not** yet justify moving to live alerting or Kubernetes
work as the primary focus.

The right next step is still:

1. improve the experiment quality
2. improve the operating point
3. then revisit serving and alerting

## 7. Files Produced

- `artifacts/sweeps/baseline_grid_2026_03_12/results.jsonl`
- `artifacts/sweeps/baseline_grid_2026_03_12/summary.csv`
- `artifacts/sweeps/baseline_grid_2026_03_12/best_runs.json`
