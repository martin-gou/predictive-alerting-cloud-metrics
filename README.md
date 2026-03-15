# Predictive Alerting for Cloud Metrics

This repository contains a solution for the JetBrains internship task on
predictive alerting for time-series metrics.

The main benchmark is `Exathlon`, with `SMD` used as a smaller precursor
experiment to validate the pipeline. The final recommended model is `XGBoost`
with a sliding-window incident-start forecasting formulation.

## Start Here

- Final report: [FINAL_SUBMISSION.md](./FINAL_SUBMISSION.md)

## Minimal Reproduction

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
bash scripts/download_exathlon.sh
.venv/bin/pytest
```
