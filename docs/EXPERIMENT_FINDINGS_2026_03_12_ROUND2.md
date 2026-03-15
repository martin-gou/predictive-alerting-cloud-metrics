# Experiment Findings Round 2

Updated: 2026-03-12

## 1. Why This Round Matters

This round had two goals:

1. refine the windowing setup by testing `stride`
2. compare threshold policies on the strongest candidate configurations

This round also fixed an evaluation issue:

- event-level metrics are now computed against the incidents that are actually
  forecastable in the corresponding split
- because of that fix, event recall values from this round are more trustworthy
  than the earliest results

## 2. What Was Run

### 2.1 Focused Sweep

Config:

- `configs/smd_focused_sweep.yaml`

Grid:

- `data.window_size in {30, 60}`
- `data.horizon in {5, 10}`
- `data.stride in {1, 5, 10}`
- `data.negative_ratio_train = 5`

Runner:

- `scripts/run_baseline_sweep.py`

Output:

- `artifacts/sweeps/focused_grid_2026_03_12/`

### 2.2 Threshold Policy Comparison

Config:

- `configs/smd_policy_compare.yaml`

Policies compared:

- `f1`
- `precision_floor_005`
- `false_alert_budget_100`

Candidates compared:

- `ranking_candidate = (window_size=60, horizon=10, stride=5, negative_ratio_train=5)`
- `recall_candidate = (window_size=30, horizon=5, stride=10, negative_ratio_train=5)`

Runner:

- `scripts/run_policy_compare.py`

Output:

- `artifacts/sweeps/policy_compare_2026_03_12/`

## 3. Focused Sweep Findings

### 3.1 Best ranking configuration is still the 60/10/5 setup

Best XGBoost `PR-AUC`:

- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`

Metrics:

- `PR-AUC = 0.0166`
- `ROC-AUC = 0.5939`
- `F1 = 0.0217`
- `event_recall = 0.0133`
- `false_alerts = 22`

Interpretation:

- this remains the best ranking-oriented baseline configuration
- it is conservative, but operationally much cleaner than the more recall-heavy
  alternatives

### 3.2 Best early-warning configuration moved to 30/5/10

Best XGBoost event recall:

- `window_size = 30`
- `horizon = 5`
- `stride = 10`
- `negative_ratio_train = 5`

Metrics:

- `PR-AUC = 0.0106`
- `ROC-AUC = 0.6057`
- `F1 = 0.0255`
- `event_recall = 0.1053`
- `false_alerts = 272`

Interpretation:

- this is the strongest recall-oriented baseline so far
- it is much noisier than the ranking-oriented candidate

### 3.3 Stride is now much clearer

Average XGBoost metrics by stride:

- `stride = 1 -> PR-AUC 0.00935, event_recall 0.03378, false_alerts 25.75`
- `stride = 5 -> PR-AUC 0.01288, event_recall 0.03374, false_alerts 73.75`
- `stride = 10 -> PR-AUC 0.00992, event_recall 0.03974, false_alerts 99.25`

Average test window counts:

- `stride = 1 -> 132,916.5`
- `stride = 5 -> 26,599.5`
- `stride = 10 -> 13,311.5`

Interpretation:

- `stride = 1` is not attractive: nearly the same recall as `stride = 5`, lower
  ranking quality, and much higher compute cost
- `stride = 10` improves recall slightly on average, but increases false alerts
  and reduces PR-AUC
- `stride = 5` is the best default operating point for the next round

### 3.4 Short windows still help recall

Average XGBoost metrics by window size:

- `window_size = 30 -> PR-AUC 0.01133, event_recall 0.05583, false_alerts 106.83`
- `window_size = 60 -> PR-AUC 0.01011, event_recall 0.01568, false_alerts 25.67`

Interpretation:

- shorter windows remain better for incident coverage
- the cost is a much noisier alert stream

### 3.5 Horizon still changes what "good" means

Average XGBoost metrics by horizon:

- `horizon = 5 -> PR-AUC 0.00888, event_recall 0.03781, false_alerts 77.83`
- `horizon = 10 -> PR-AUC 0.01255, event_recall 0.03369, false_alerts 54.67`

Interpretation:

- `horizon = 10` remains easier to rank and somewhat cleaner operationally
- `horizon = 5` still has slightly better event recall
- this is a real tradeoff, not noise

## 4. Threshold Policy Findings

### 4.1 Ranking candidate benefits from a false-alert budget policy

Candidate:

- `window_size = 60`
- `horizon = 10`
- `stride = 5`

XGBoost under different policies:

- `f1 -> event_recall 0.0133, false_alerts 22, precision 0.0571, threshold 0.9116`
- `precision_floor_005 -> event_recall 0.0133, false_alerts 22, precision 0.0571, threshold 0.9116`
- `false_alert_budget_100 -> event_recall 0.0400, false_alerts 45, precision 0.0811, threshold 0.8537`

Interpretation:

- for the ranking-oriented candidate, a false-alert budget policy is clearly
  better than plain F1 thresholding
- it improves event recall by about 3x while keeping false alerts moderate
- this is the strongest operational result of the round

### 4.2 Recall candidate is very sensitive to threshold policy

Candidate:

- `window_size = 30`
- `horizon = 5`
- `stride = 10`

XGBoost under different policies:

- `f1 -> event_recall 0.1053, false_alerts 272, precision 0.0145, threshold 0.6769`
- `precision_floor_005 -> event_recall 0.0526, false_alerts 46, precision 0.0417, threshold 0.9200`
- `false_alert_budget_100 -> event_recall 0.0000, false_alerts 0, precision 0.0000, threshold 0.9914`

Interpretation:

- the recall-oriented candidate can be made much cleaner by using a precision
  floor, but at the cost of halving event recall
- the false-alert budget policy is too conservative for this candidate under the
  current score distribution

### 4.3 Threshold policy is not a cosmetic detail

Key takeaway:

- thresholding changes the model's operating point as much as many model changes
- this justifies treating threshold policy as a first-class part of the project
  design, not as a post-processing afterthought

## 5. Updated Recommendation

### Best general-purpose baseline for the next round

Use:

- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`
- XGBoost
- threshold policy: `false_alert_budget_100`

Reason:

- best combination of ranking quality and controlled alerting so far

### Best recall-oriented baseline for analysis

Use:

- `window_size = 30`
- `horizon = 5`
- `stride = 10`
- `negative_ratio_train = 5`
- XGBoost
- threshold policy: `precision_floor_005`

Reason:

- this is the cleanest high-recall candidate tested so far
- it is useful for comparing against the more conservative ranking candidate

## 6. Implications for the Deep Model Stage

The next TCN runs should not use the original base config blindly.

They should use:

1. the ranking-oriented candidate with `false_alert_budget_100`
2. the recall-oriented candidate with `precision_floor_005`

Why:

- these two setups now represent the clearest operational tradeoff in the
  project
- if TCN cannot beat them, that is still a useful result

## 7. Concrete Next Plan

### Phase 1

Train TCN on the two selected candidate configurations above.

Goal:

- determine whether sequence modeling improves event recall without exploding
  false alerts

### Phase 2

Add error analysis for the stronger candidate:

- which incidents receive no alert
- which incidents are only caught very late
- whether false alerts cluster before true incidents

### Phase 3

Add plots for the report:

- precision-recall curves
- event recall vs false alerts
- threshold sweep plots for the two candidate settings

### Phase 4

Only after the above is stable, resume the serving and alerting layer.

## 8. Files Produced

- `artifacts/sweeps/focused_grid_2026_03_12/summary.csv`
- `artifacts/sweeps/focused_grid_2026_03_12/best_runs.json`
- `artifacts/sweeps/policy_compare_2026_03_12/summary.csv`
- `artifacts/sweeps/policy_compare_2026_03_12/results.jsonl`
