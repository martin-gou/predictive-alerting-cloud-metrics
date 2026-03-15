from __future__ import annotations

import argparse

from incident_forecasting.config import load_config
from incident_forecasting.experiments.baseline_runner import run_baseline_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline models on SMD.")
    parser.add_argument("--config", default="configs/smd.yaml")
    parser.add_argument("--output-subdir", default="baselines")
    args = parser.parse_args()

    config = load_config(args.config)
    run_baseline_experiment(
        config,
        output_subdir=args.output_subdir,
        save_models=True,
        save_predictions=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
