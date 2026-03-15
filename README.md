# Predictive Alerting for Cloud Metrics

This repository is a complete solution for the JetBrains internship task:

> Predict whether an incident will occur within the next `H` time steps from the
> previous `W` steps of one or more time-series metrics.

The project formulates predictive alerting as a supervised sliding-window
forecasting problem over multivariate operational metrics. The main benchmark is
`Exathlon`, with `SMD` used as a precursor benchmark to validate the pipeline
and de-risk the formulation.

## Reviewer Start Here

- Final report: [FINAL_SUBMISSION.md](./FINAL_SUBMISSION.md)
- Main Exathlon report: [EXATHLON_MODEL_COMPARISON_2026_03_14.md](./docs/EXATHLON_MODEL_COMPARISON_2026_03_14.md)
- Exathlon time-scale sweep: [EXATHLON_WH_SWEEP_2026_03_14.md](./docs/EXATHLON_WH_SWEEP_2026_03_14.md)
- Exathlon neural follow-up: [EXATHLON_NEURAL_FOLLOWUP_2026_03_14.md](./docs/EXATHLON_NEURAL_FOLLOWUP_2026_03_14.md)
- Exathlon threshold-policy follow-up: [EXATHLON_POLICY_FOLLOWUP_2026_03_14.md](./docs/EXATHLON_POLICY_FOLLOWUP_2026_03_14.md)

## Main Result

The final recommended model is `XGBoost` on Exathlon.

Best ranking-oriented Exathlon configuration:

- dataset: `Exathlon`
- window size: `W = 120`
- forecast horizon: `H = 20`
- stride: `5`
- threshold policy: `false_alert_budget`

Key test metrics:

- `PR-AUC = 0.0663`
- `ROC-AUC = 0.8726`
- `F1 = 0.1014`
- `event_recall = 0.3636`
- `false_alerts = 236`

Important qualitative finding:

- `LSTM` becomes competitive on Exathlon after tuning the forecasting time
  scale, especially at `W = 120`, `H = 20`
- but `XGBoost` remains the most reliable operational model overall

## What Is Implemented

- supervised incident-start forecasting with sliding windows
- incident interval construction from anomaly labels
- chronological train/validation/test splits
- baselines:
  - rule-based
  - Logistic Regression
  - XGBoost
- neural models:
  - TCN
  - LSTM
  - Transformer
- Exathlon-specific `W/H` sweep
- threshold-policy comparison
- saved-prediction policy analysis
- evidence generation:
  - metrics tables
  - PR curves
  - alert tradeoff figures
- tests for core data, feature, and model utilities

## Data

Main dataset:

- `Exathlon`

Precursor dataset:

- `SMD`

Why this split:

- `SMD` is lightweight and useful for debugging the formulation
- `Exathlon` is the stronger main benchmark because it is closer to real
  operational monitoring traces

## Minimal Reproduction

Create an environment and install dependencies:

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Download Exathlon:

```bash
bash scripts/download_exathlon.sh
```

Run tests:

```bash
.venv/bin/pytest
```

Reproduce the main Exathlon baseline comparison:

```bash
.venv/bin/python scripts/train_baselines.py --config configs/exathlon_model_comparison.yaml --output-subdir exathlon_model_comparison_2026_03_14/baselines
.venv/bin/python scripts/train_lstm.py --config configs/exathlon_model_comparison.yaml
.venv/bin/python scripts/train_transformer.py --config configs/exathlon_model_comparison.yaml
.venv/bin/python scripts/train_tcn.py --config configs/exathlon_model_comparison.yaml
.venv/bin/python scripts/render_model_comparison_evidence.py --experiment-dir artifacts/exathlon_model_comparison_2026_03_14 --output-dir docs/evidence/exathlon_model_comparison_2026_03_14 --title-prefix "Exathlon Full"
```

Reproduce the Exathlon time-scale sweep:

```bash
.venv/bin/python scripts/run_baseline_sweep.py --config configs/exathlon_wh_sweep.yaml
.venv/bin/python scripts/render_sweep_evidence.py --summary-csv artifacts/sweeps/exathlon_wh_grid_2026_03_14/summary.csv --output-dir docs/evidence/exathlon_wh_grid_2026_03_14 --title-prefix "Exathlon W/H Sweep"
```

Reproduce the LSTM threshold-policy follow-up:

```bash
.venv/bin/python scripts/run_saved_policy_compare.py --config configs/exathlon_saved_policy_compare.yaml
.venv/bin/python scripts/render_saved_policy_compare.py --summary-csv artifacts/sweeps/exathlon_saved_policy_compare_2026_03_14/summary.csv --output-dir docs/evidence/exathlon_saved_policy_compare_2026_03_14
```

## Repository Layout

- `FINAL_SUBMISSION.md`: final reviewer-facing report
- `docs/`: experiment reports and evidence references
- `configs/`: experiment configurations
- `scripts/`: training, sweep, and rendering entrypoints
- `src/incident_forecasting/`: data pipeline, models, evaluation, and utilities
- `tests/`: unit tests

## Status

Core implementation, experiments, and report materials are complete.  
Current test status: `10 passed`.
