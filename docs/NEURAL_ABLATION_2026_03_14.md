# Neural Capacity Ablation on SMD

Updated: 2026-03-14

## 1. Goal

After the first same-condition comparison, one reasonable question was whether
`LSTM` and `Transformer` underperformed simply because the neural models were
too small or too plain.

This ablation tested that hypothesis directly on the same `SMD` forecasting
setup.

## 2. Shared Setup

The data and evaluation settings were kept fixed:

- dataset: `SMD`
- `window_size = 60`
- `horizon = 10`
- `stride = 5`
- `negative_ratio_train = 5`
- threshold policy: `false_alert_budget`
- validation false-alert budget: `100`
- cooldown: `10`

This keeps the ablation focused on model capacity and training recipe, not on
changing the task itself.

## 3. What Changed

### 3.1 LSTM

Base model:

- hidden size `64`
- `2` layers
- unidirectional
- `last` pooling
- standard weighted BCE

Ablation model:

- hidden size `128`
- `2` layers
- bidirectional
- `mean` pooling
- balanced sampling
- focal loss

Parameter count:

- base `LSTM`: `59,969`
- ablation `LSTM`: `567,553`

### 3.2 Transformer

Base model:

- `d_model = 64`
- `nhead = 4`
- `2` encoder layers
- feedforward dimension `128`
- `last` pooling
- standard weighted BCE

Ablation model:

- `d_model = 128`
- `nhead = 8`
- `3` encoder layers
- feedforward dimension `256`
- `mean` pooling
- balanced sampling
- focal loss

Parameter count:

- base `Transformer`: `69,633`
- ablation `Transformer`: `402,817`

## 4. Results

### 4.1 Numerical comparison

| Model | Params | PR-AUC | ROC-AUC | Event Recall | False Alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| LSTM base | 59,969 | 0.0055 | 0.5009 | 0.0000 | 107 |
| LSTM ablation | 567,553 | 0.0055 | 0.5098 | 0.0000 | 0 |
| Transformer base | 69,633 | 0.0073 | 0.5164 | 0.0000 | 115 |
| Transformer ablation | 402,817 | 0.0056 | 0.4762 | 0.0000 | 3 |
| XGBoost reference | - | 0.0166 | 0.5939 | 0.0400 | 45 |

### 4.2 Validation behavior

Validation PR-AUC during training did not show a meaningful improvement:

- enhanced `LSTM`: around `0.0066` to `0.0077`
- enhanced `Transformer`: peaked around `0.0095`

Those values do not indicate a clear jump over the previous same-condition
neural runs.

## 5. Interpretation

### 5.1 The models were not simply "too small"

This ablation increased parameter count substantially:

- `LSTM`: about `9.5x` larger
- `Transformer`: about `5.8x` larger

Even with larger capacity and a more favorable recipe, neither model improved
its test-time incident recovery. Both still produced `event_recall = 0.0` under
the shared threshold policy.

That makes the "the neural models just need to be bigger" explanation much less
convincing.

### 5.2 The task setup currently favors XGBoost

The stronger explanation is that this version of the task is better aligned
with the tree baseline:

- `XGBoost` uses strong window statistics such as mean, std, min, max, last
  value, delta, and slope
- the forecasting horizon is short
- the dataset is small and highly imbalanced
- the labels are adapted from anomaly points to incident-start forecasting

In other words, the project is not showing that neural models are always weak.
It is showing that on this particular `SMD` formulation, a tuned
feature-based model is the better fit.

### 5.3 Recipe changes alone also did not solve the problem

Balanced sampling and focal loss did change behavior:

- the enhanced `LSTM` became much more conservative
- the enhanced `Transformer` also emitted very few alerts

But they did not improve the useful ranking region enough to create a better
alerting operating point.

This suggests that the bottleneck is not just class imbalance in optimization.

## 6. Conclusion

Based on this ablation, the current evidence supports the following conclusion:

`LSTM` and `Transformer` are underperforming on SMD mainly because of the task
formulation, data scale, label sparsity, and calibration challenge, not simply
because the first neural models were too small.

## 7. Files Produced

Configs:

- `configs/smd_neural_ablation.yaml`

Outputs:

- `artifacts/neural_ablation_2026_03_14/lstm_large_recipe/metrics.json`
- `artifacts/neural_ablation_2026_03_14/transformer_large_recipe/metrics.json`
