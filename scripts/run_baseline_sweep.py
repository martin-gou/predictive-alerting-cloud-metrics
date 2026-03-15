from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
from pathlib import Path

from incident_forecasting.config import load_config
from incident_forecasting.experiments.baseline_runner import run_baseline_experiment


def set_nested(config: dict, key: str, value) -> None:
    if "." not in key:
        config["data"][key] = value
        return

    parts = key.split(".")
    current = config
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a baseline sweep over SMD configs.")
    parser.add_argument("--config", default="configs/smd_sweep.yaml")
    args = parser.parse_args()

    sweep_config = load_config(args.config)
    base_config = load_config(sweep_config["base_config"])
    grid = sweep_config["grid"]
    output_subdir = sweep_config["analysis"]["output_subdir"]
    primary_model = sweep_config["analysis"]["primary_model"]

    parameter_names = list(grid.keys())
    combinations = list(itertools.product(*(grid[name] for name in parameter_names)))
    output_dir = Path(base_config["training"]["output_dir"]) / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_idx, values in enumerate(combinations, start=1):
        config = copy.deepcopy(base_config)
        for name, value in zip(parameter_names, values):
            set_nested(config, name, value)

        tag = ",".join(f"{name}={value}" for name, value in zip(parameter_names, values))
        print(f"[{run_idx}/{len(combinations)}] {tag}", flush=True)
        results = run_baseline_experiment(
            config,
            output_subdir=f"{output_subdir}/run_{run_idx:02d}",
            save_models=False,
            verbose=False,
        )

        row = {
            "run_id": run_idx,
            **{name: value for name, value in zip(parameter_names, values)},
            "train_windows": results["dataset_summary"]["train_windows"],
            "val_windows": results["dataset_summary"]["val_windows"],
            "test_windows": results["dataset_summary"]["test_windows"],
        }
        for model_name, metrics in results["metrics"].items():
            if metrics is None:
                continue
            row[f"{model_name}_pr_auc"] = metrics["pr_auc"]
            row[f"{model_name}_roc_auc"] = metrics["roc_auc"]
            row[f"{model_name}_f1"] = metrics["f1"]
            row[f"{model_name}_event_recall"] = metrics["event_recall"]
            row[f"{model_name}_false_alerts"] = metrics["false_alerts"]
        rows.append(row)

    jsonl_path = output_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    csv_path = output_dir / "summary.csv"
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    primary_rows = [row for row in rows if f"{primary_model}_pr_auc" in row]
    best_pr = max(primary_rows, key=lambda row: row[f"{primary_model}_pr_auc"])
    best_event = max(primary_rows, key=lambda row: row[f"{primary_model}_event_recall"])
    lowest_false_alerts = min(primary_rows, key=lambda row: row[f"{primary_model}_false_alerts"])

    best_path = output_dir / "best_runs.json"
    with best_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best_pr_auc": best_pr,
                "best_event_recall": best_event,
                "lowest_false_alerts": lowest_false_alerts,
            },
            handle,
            indent=2,
        )

    print(f"Wrote sweep results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
