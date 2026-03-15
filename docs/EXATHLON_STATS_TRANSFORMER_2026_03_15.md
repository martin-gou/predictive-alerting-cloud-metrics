# Exathlon StatsTransformer Follow-Up

Updated: 2026-03-15

## 1. Question

This experiment tests a very specific question:

> What happens if the `Transformer` does not consume the raw time-series window,
> but instead consumes the same handcrafted window statistics used by
> `XGBoost`?

I call this model `StatsTransformer`.

## 2. What Changed

The original `Transformer` in this project uses the raw sliding window:

- input shape: `W x D`
- tokens correspond to time steps

The new `StatsTransformer` uses the same handcrafted window statistics as
`XGBoost`:

- `mean`
- `std`
- `min`
- `max`
- `last`
- `last - first`
- `slope`

Instead of flattening those statistics into one long vector as `XGBoost` does,
I group them into `7` tokens, each with feature dimension `D`, and feed those
tokens into a Transformer encoder.

So this is not a tree model. It is still a Transformer, but on top of the
engineered features.

## 3. Files

Implementation:

- [train_stats_transformer.py](../scripts/train_stats_transformer.py)
- [window_stats.py](../src/incident_forecasting/features/window_stats.py)
- [datasets.py](../src/incident_forecasting/data/datasets.py)

Configs:

- [exathlon_stats_transformer_recall.yaml](../configs/exathlon_stats_transformer_recall.yaml)
- [exathlon_stats_transformer_ranking.yaml](../configs/exathlon_stats_transformer_ranking.yaml)

Metrics:

- [recall metrics.json](../artifacts/exathlon_stats_transformer_recall_2026_03_15/stats_transformer/metrics.json)
- [ranking metrics.json](../artifacts/exathlon_stats_transformer_ranking_2026_03_15/stats_transformer/metrics.json)

## 4. Results

### 4.1 Exathlon recall-oriented setting: `W = 60`, `H = 20`

| Model | PR-AUC | ROC-AUC | F1 | Event Recall | False Alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.0539 | 0.8206 | 0.1005 | 0.4400 | 283 |
| Raw Transformer | 0.0250 | 0.6151 | 0.0367 | 0.0400 | 6 |
| StatsTransformer | 0.0196 | 0.6414 | 0.0046 | 0.0400 | 439 |

Interpretation:

- on `60/20`, replacing raw-sequence input with XGBoost-style statistics does
  **not** help
- `StatsTransformer` is slightly worse than the raw Transformer on `PR-AUC`
- it is much noisier under the shared threshold policy

### 4.2 Exathlon ranking-oriented setting: `W = 120`, `H = 20`

| Model | PR-AUC | ROC-AUC | F1 | Event Recall | False Alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.0663 | 0.8726 | 0.1014 | 0.3636 | 236 |
| Raw Transformer | 0.0132 | 0.4857 | 0.0044 | 0.0455 | 213 |
| StatsTransformer | 0.0431 | 0.7143 | 0.0313 | 0.1818 | 285 |

Interpretation:

- on `120/20`, the change helps **a lot**
- `StatsTransformer` is much stronger than the raw Transformer
- but it still does not beat `XGBoost`

## 5. Main Takeaways

### 5.1 The handcrafted XGBoost features do contain useful signal for a Transformer

This is clearly true on the ranking-oriented Exathlon setting.

Going from raw Transformer to StatsTransformer on `120/20` changes:

- `PR-AUC: 0.0132 -> 0.0431`
- `event_recall: 0.0455 -> 0.1818`

So the feature representation matters a lot.

### 5.2 But XGBoost still uses those same features better

Even after giving the Transformer the same statistical input family,
`XGBoost` remains better:

- `PR-AUC: 0.0663 vs 0.0431`
- `event_recall: 0.3636 vs 0.1818`

This suggests that for the current Exathlon setup, the task is still more
tabular than sequence-like after feature engineering.

### 5.3 The answer depends on the time scale

On `60/20`, StatsTransformer does not help.

On `120/20`, StatsTransformer helps a lot.

So the conclusion is not simply:

- "feature input is better"

but rather:

- "feature input helps when the longer Exathlon window gives those summary
  statistics enough context to become informative"

## 6. Conclusion

If the Transformer uses XGBoost-style statistical features instead of the raw
sequence:

- it can become substantially better than the raw Transformer
- but in the current experiments it still does **not** beat `XGBoost`

The most accurate summary is:

> the handcrafted feature representation is valuable, but `XGBoost` remains the
> strongest model for exploiting it in this project.
