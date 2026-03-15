from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np

from incident_forecasting.config import load_config
from incident_forecasting.data.windows import WindowRecord
from incident_forecasting.evaluation.metrics import classification_metrics
from incident_forecasting.experiments.baseline_runner import grouped_event_metrics, select_threshold
from incident_forecasting.pipeline import PreparedData, prepare_data, set_global_seed


def set_nested(config: dict, key: str, value) -> None:
    parts = key.split(".")
    current = config
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


def apply_overrides(config: dict, overrides: dict[str, object]) -> None:
    for key, value in overrides.items():
        set_nested(config, key, value)


def prediction_path(experiment_dir: Path, model_name: str, split_name: str) -> Path:
    if model_name in {"rule_based", "logistic_regression", "xgboost"}:
        return experiment_dir / "baselines" / "predictions" / f"{model_name}_{split_name}.csv"
    return experiment_dir / model_name / "predictions" / f"{model_name}_{split_name}.csv"


def load_prediction_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rows_to_records(rows: list[dict[str, str]]) -> list[WindowRecord]:
    return [
        WindowRecord(
            machine=row["machine"],
            end_idx=int(row["end_idx"]),
            label=int(row["label"]),
            split=row["split"],
            target_incident_start=int(row["target_incident_start"]) if row["target_incident_start"] else None,
        )
        for row in rows
    ]


def rows_to_scores(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    return labels, scores


def prepared_for_run(config_path: str, cache: dict[str, PreparedData], seed: int) -> PreparedData:
    if config_path not in cache:
        config = load_config(config_path)
        set_global_seed(seed)
        cache[config_path] = prepare_data(config)
    return cache[config_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare threshold policies using saved prediction CSVs.")
    parser.add_argument("--config", default="configs/exathlon_saved_policy_compare.yaml")
    args = parser.parse_args()

    compare_config = load_config(args.config)
    output_dir = Path(compare_config["analysis"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    prepared_cache: dict[str, PreparedData] = {}
    rows = []

    for run in compare_config["runs"]:
        config_path = str(run["config_path"])
        base_config = load_config(config_path)
        prepared = prepared_for_run(
            config_path=config_path,
            cache=prepared_cache,
            seed=int(base_config["seed"]),
        )

        model_name = str(run["model_name"])
        experiment_dir = Path(str(run["experiment_dir"]))
        val_rows = load_prediction_rows(prediction_path(experiment_dir, model_name, "val"))
        test_rows = load_prediction_rows(prediction_path(experiment_dir, model_name, "test"))
        val_labels, val_scores = rows_to_scores(val_rows)
        test_labels, test_scores = rows_to_scores(test_rows)
        val_records = rows_to_records(val_rows)
        test_records = rows_to_records(test_rows)

        if len(val_records) != len(prepared.split_records["val"]) or len(test_records) != len(prepared.split_records["test"]):
            raise ValueError(f"Prediction row count mismatch for {run['name']}.")

        for policy in compare_config["policies"]:
            config = copy.deepcopy(base_config)
            apply_overrides(config, policy["overrides"])
            threshold = select_threshold(
                val_labels,
                val_scores,
                val_records=val_records,
                config=config,
                incident_starts_by_machine=prepared.split_incident_starts["val"],
            )
            classification = classification_metrics(test_labels, test_scores, threshold=threshold)
            event_level = grouped_event_metrics(
                test_records,
                test_scores,
                threshold=threshold,
                incident_starts_by_machine=prepared.split_incident_starts["test"],
                horizon=int(config["data"]["horizon"]),
                cooldown=int(config["evaluation"]["cooldown_steps"]),
            )
            row = {
                "run_name": run["name"],
                "model_name": model_name,
                "policy_name": policy["name"],
                "window_size": config["data"]["window_size"],
                "horizon": config["data"]["horizon"],
                "stride": config["data"]["stride"],
                "pr_auc": classification.pr_auc,
                "roc_auc": classification.roc_auc,
                "precision": classification.precision,
                "recall": classification.recall,
                "f1": classification.f1,
                "threshold": classification.threshold,
                "event_recall": event_level["event_recall"],
                "mean_lead_time": event_level["mean_lead_time"],
                "median_lead_time": event_level["median_lead_time"],
                "false_alerts": event_level["false_alerts"],
                "total_alerts": event_level["total_alerts"],
                "alerts_per_incident": event_level["alerts_per_incident"],
            }
            rows.append(row)

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote saved policy comparison results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
