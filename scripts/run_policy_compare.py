from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

from incident_forecasting.config import load_config
from incident_forecasting.experiments.baseline_runner import run_baseline_experiment


def set_nested(config: dict, key: str, value) -> None:
    parts = key.split(".")
    current = config
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


def apply_overrides(config: dict, overrides: dict[str, object]) -> None:
    for key, value in overrides.items():
        set_nested(config, key, value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare threshold policies on selected configs.")
    parser.add_argument("--config", default="configs/smd_policy_compare.yaml")
    args = parser.parse_args()

    compare_config = load_config(args.config)
    base_config = load_config(compare_config["base_config"])
    output_subdir = compare_config["analysis"]["output_subdir"]
    output_dir = Path(base_config["training"]["output_dir"]) / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in compare_config["runs"]:
        for policy in compare_config["policies"]:
            config = copy.deepcopy(base_config)
            apply_overrides(config, run["overrides"])
            apply_overrides(config, policy["overrides"])
            name = f"{run['name']}__{policy['name']}"
            print(f"running {name}", flush=True)
            results = run_baseline_experiment(
                config,
                output_subdir=f"{output_subdir}/{name}",
                save_models=False,
                verbose=False,
            )

            row = {
                "run_name": run["name"],
                "policy_name": policy["name"],
                "window_size": config["data"]["window_size"],
                "horizon": config["data"]["horizon"],
                "stride": config["data"]["stride"],
                "negative_ratio_train": config["data"]["negative_ratio_train"],
                "train_windows": results["dataset_summary"]["train_windows"],
                "val_windows": results["dataset_summary"]["val_windows"],
                "test_windows": results["dataset_summary"]["test_windows"],
                "val_incidents": results["dataset_summary"]["val_incidents"],
                "test_incidents": results["dataset_summary"]["test_incidents"],
            }
            for model_name, metrics in results["metrics"].items():
                if metrics is None:
                    continue
                row[f"{model_name}_pr_auc"] = metrics["pr_auc"]
                row[f"{model_name}_f1"] = metrics["f1"]
                row[f"{model_name}_precision"] = metrics["precision"]
                row[f"{model_name}_recall"] = metrics["recall"]
                row[f"{model_name}_event_recall"] = metrics["event_recall"]
                row[f"{model_name}_false_alerts"] = metrics["false_alerts"]
                row[f"{model_name}_threshold"] = metrics["threshold"]
            rows.append(row)

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote policy comparison results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
