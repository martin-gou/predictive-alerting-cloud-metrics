from __future__ import annotations

import csv
import json
import pickle
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from incident_forecasting.evaluation.metrics import (
    apply_cooldown,
    candidate_thresholds,
    choose_threshold,
    classification_metrics,
)
from incident_forecasting.features.window_stats import build_feature_matrix
from incident_forecasting.models.baselines import positive_class_weight, train_logistic_regression, train_xgboost
from incident_forecasting.models.rule_based import score_window
from incident_forecasting.pipeline import PreparedData, prepare_data, set_global_seed


def grouped_event_metrics(
    records,
    scores,
    threshold,
    incident_starts_by_machine,
    horizon,
    cooldown,
):
    per_machine_alerts = defaultdict(list)
    for record, score in zip(records, scores):
        if score >= threshold:
            per_machine_alerts[record.machine].append(record.end_idx)

    recovered = 0
    total_incidents = 0
    lead_times: list[int] = []
    false_alerts = 0
    total_alerts = 0
    for machine, starts in incident_starts_by_machine.items():
        alerts = apply_cooldown(per_machine_alerts.get(machine, []), cooldown_steps=cooldown)
        total_incidents += len(starts)
        total_alerts += len(alerts)
        for start in starts:
            valid_alerts = [alert for alert in alerts if start - horizon <= alert <= start - 1]
            if valid_alerts:
                recovered += 1
                lead_times.append(start - min(valid_alerts))
        for alert in alerts:
            if not any(alert + 1 <= start <= alert + horizon for start in starts):
                false_alerts += 1

    return {
        "event_recall": float(recovered / total_incidents) if total_incidents else 0.0,
        "mean_lead_time": float(np.mean(lead_times)) if lead_times else None,
        "median_lead_time": float(np.median(lead_times)) if lead_times else None,
        "false_alerts": int(false_alerts),
        "total_alerts": int(total_alerts),
        "alerts_per_incident": float(total_alerts / total_incidents) if total_incidents else 0.0,
    }


def select_threshold(
    val_labels: np.ndarray,
    val_scores: np.ndarray,
    val_records,
    config: dict[str, Any],
    incident_starts_by_machine: dict[str, list[int]],
) -> float:
    policy = config["evaluation"]["threshold_policy"]
    if policy in {"f1", "precision_floor"}:
        return choose_threshold(
            val_labels,
            val_scores,
            policy=policy,
            min_precision=config["evaluation"].get("min_precision"),
        )

    if policy == "false_alert_budget":
        thresholds = candidate_thresholds(val_scores)
        max_false_alerts = int(config["evaluation"]["max_false_alerts"])
        best_threshold = float(thresholds[-1])
        best_tuple: tuple[float, float, float] | None = None
        for threshold in thresholds:
            predictions = (val_scores >= threshold).astype(np.int64)
            class_precision = float(
                ((predictions == 1) & (val_labels == 1)).sum() / max((predictions == 1).sum(), 1)
            )
            event_level = grouped_event_metrics(
                val_records,
                val_scores,
                threshold=threshold,
                incident_starts_by_machine=incident_starts_by_machine,
                horizon=int(config["data"]["horizon"]),
                cooldown=int(config["evaluation"]["cooldown_steps"]),
            )
            candidate = (
                float(event_level["event_recall"]),
                class_precision,
                -float(event_level["false_alerts"]),
            )
            if event_level["false_alerts"] <= max_false_alerts and (
                best_tuple is None or candidate > best_tuple
            ):
                best_tuple = candidate
                best_threshold = float(threshold)

        if best_tuple is not None:
            return best_threshold

        fallback_threshold = float(thresholds[-1])
        fallback_tuple: tuple[float, float, float] | None = None
        for threshold in thresholds:
            predictions = (val_scores >= threshold).astype(np.int64)
            class_precision = float(
                ((predictions == 1) & (val_labels == 1)).sum() / max((predictions == 1).sum(), 1)
            )
            event_level = grouped_event_metrics(
                val_records,
                val_scores,
                threshold=threshold,
                incident_starts_by_machine=incident_starts_by_machine,
                horizon=int(config["data"]["horizon"]),
                cooldown=int(config["evaluation"]["cooldown_steps"]),
            )
            candidate = (
                -float(event_level["false_alerts"]),
                float(event_level["event_recall"]),
                class_precision,
            )
            if fallback_tuple is None or candidate > fallback_tuple:
                fallback_tuple = candidate
                fallback_threshold = float(threshold)
        return fallback_threshold

    raise ValueError(f"Unsupported threshold policy: {policy}")


def rule_scores(prepared: PreparedData, records, window_size: int) -> np.ndarray:
    scores = []
    for record in records:
        machine = prepared.machines[record.machine]
        start_idx = record.end_idx - window_size + 1
        window = machine.full_series[start_idx : record.end_idx + 1]
        scores.append(score_window(window))
    return np.asarray(scores, dtype=np.float32)


def evaluate_model(
    name: str,
    val_labels: np.ndarray,
    val_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    test_records,
    config: dict[str, Any],
    prepared: PreparedData,
    verbose: bool = True,
) -> tuple[dict[str, Any], float]:
    threshold = select_threshold(
        val_labels,
        val_scores,
        val_records=prepared.split_records["val"],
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
    payload = asdict(classification)
    payload.update(event_level)
    if verbose:
        print(f"{name}: {json.dumps(payload, indent=2)}")
    return payload, threshold


def save_prediction_rows(
    output_dir: Path,
    model_name: str,
    split_name: str,
    records,
    scores: np.ndarray,
    threshold: float,
) -> None:
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    path = predictions_dir / f"{model_name}_{split_name}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "machine",
                "split",
                "end_idx",
                "label",
                "target_incident_start",
                "score",
                "threshold",
                "predicted_positive",
            ],
        )
        writer.writeheader()
        for record, score in zip(records, scores):
            writer.writerow(
                {
                    "machine": record.machine,
                    "split": split_name,
                    "end_idx": record.end_idx,
                    "label": record.label,
                    "target_incident_start": record.target_incident_start,
                    "score": float(score),
                    "threshold": float(threshold),
                    "predicted_positive": int(score >= threshold),
                }
            )


def save_metrics_table(output_dir: Path, metrics: dict[str, dict[str, Any] | None]) -> None:
    path = output_dir / "model_metrics.csv"
    fieldnames = [
        "model",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "event_recall",
        "mean_lead_time",
        "median_lead_time",
        "false_alerts",
        "total_alerts",
        "alerts_per_incident",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, payload in metrics.items():
            if payload is None:
                continue
            writer.writerow({"model": model_name, **payload})


def run_baseline_experiment(
    config: dict[str, Any],
    output_subdir: str = "baselines",
    save_models: bool = True,
    save_predictions: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    set_global_seed(int(config["seed"]))
    prepared = prepare_data(config)
    window_size = int(config["data"]["window_size"])

    x_train, y_train, _ = build_feature_matrix(prepared.machines, prepared.split_records["train"], window_size)
    x_val, y_val, _ = build_feature_matrix(prepared.machines, prepared.split_records["val"], window_size)
    x_test, y_test, _ = build_feature_matrix(prepared.machines, prepared.split_records["test"], window_size)

    val_rule_scores = rule_scores(prepared, prepared.split_records["val"], window_size=window_size)
    test_rule_scores = rule_scores(prepared, prepared.split_records["test"], window_size=window_size)
    metrics_rule, threshold_rule = evaluate_model(
        "rule_based",
        y_val,
        val_rule_scores,
        y_test,
        test_rule_scores,
        prepared.split_records["test"],
        config,
        prepared,
        verbose=verbose,
    )

    lr_cfg = config["training"]["logistic_regression"]
    logistic = train_logistic_regression(
        x_train,
        y_train,
        max_iter=int(lr_cfg["max_iter"]),
        c=float(lr_cfg["c"]),
        random_state=int(config["seed"]),
    )
    val_lr_scores = logistic.predict_proba(x_val)[:, 1]
    test_lr_scores = logistic.predict_proba(x_test)[:, 1]
    metrics_lr, threshold_lr = evaluate_model(
        "logistic_regression",
        y_val,
        val_lr_scores,
        y_test,
        test_lr_scores,
        prepared.split_records["test"],
        config,
        prepared,
        verbose=verbose,
    )

    xgb_cfg = config["training"]["xgboost"]
    xgboost_model = train_xgboost(
        x_train,
        y_train,
        scale_pos_weight=positive_class_weight(y_train),
        params=xgb_cfg,
        random_state=int(config["seed"]),
    )
    metrics_xgb = None
    threshold_xgb = None
    val_xgb_scores = None
    test_xgb_scores = None
    if xgboost_model is not None:
        val_xgb_scores = xgboost_model.predict_proba(x_val)[:, 1]
        test_xgb_scores = xgboost_model.predict_proba(x_test)[:, 1]
        metrics_xgb, threshold_xgb = evaluate_model(
            "xgboost",
            y_val,
            val_xgb_scores,
            y_test,
            test_xgb_scores,
            prepared.split_records["test"],
            config,
            prepared,
            verbose=verbose,
        )
    elif verbose:
        print("xgboost is not installed; skipping XGBoost baseline.")

    results = {
        "config": config,
        "metrics": {
            "rule_based": metrics_rule,
            "logistic_regression": metrics_lr,
            "xgboost": metrics_xgb,
        },
        "thresholds": {
            "rule_based": threshold_rule,
            "logistic_regression": threshold_lr,
            "xgboost": threshold_xgb,
        },
        "dataset_summary": {
            "train_windows": len(prepared.split_records["train"]),
            "val_windows": len(prepared.split_records["val"]),
            "test_windows": len(prepared.split_records["test"]),
            "train_incidents": int(sum(len(v) for v in prepared.split_incident_starts["train"].values())),
            "val_incidents": int(sum(len(v) for v in prepared.split_incident_starts["val"].values())),
            "test_incidents": int(sum(len(v) for v in prepared.split_incident_starts["test"].values())),
            "train_positive_rate": float(np.mean([record.label for record in prepared.split_records["train"]])),
            "val_positive_rate": float(np.mean([record.label for record in prepared.split_records["val"]])),
            "test_positive_rate": float(np.mean([record.label for record in prepared.split_records["test"]])),
            "machines": sorted(prepared.machines.keys()),
        },
    }

    output_dir = Path(config["training"]["output_dir"]) / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_metrics_table(
        output_dir,
        {
            "rule_based": metrics_rule,
            "logistic_regression": metrics_lr,
            "xgboost": metrics_xgb,
        },
    )
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    if save_predictions:
        save_prediction_rows(
            output_dir,
            model_name="rule_based",
            split_name="val",
            records=prepared.split_records["val"],
            scores=val_rule_scores,
            threshold=threshold_rule,
        )
        save_prediction_rows(
            output_dir,
            model_name="rule_based",
            split_name="test",
            records=prepared.split_records["test"],
            scores=test_rule_scores,
            threshold=threshold_rule,
        )
        save_prediction_rows(
            output_dir,
            model_name="logistic_regression",
            split_name="val",
            records=prepared.split_records["val"],
            scores=val_lr_scores,
            threshold=threshold_lr,
        )
        save_prediction_rows(
            output_dir,
            model_name="logistic_regression",
            split_name="test",
            records=prepared.split_records["test"],
            scores=test_lr_scores,
            threshold=threshold_lr,
        )
        if val_xgb_scores is not None and test_xgb_scores is not None and threshold_xgb is not None:
            save_prediction_rows(
                output_dir,
                model_name="xgboost",
                split_name="val",
                records=prepared.split_records["val"],
                scores=val_xgb_scores,
                threshold=threshold_xgb,
            )
            save_prediction_rows(
                output_dir,
                model_name="xgboost",
                split_name="test",
                records=prepared.split_records["test"],
                scores=test_xgb_scores,
                threshold=threshold_xgb,
            )

    if save_models:
        with (output_dir / "models.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "logistic_regression": logistic,
                    "xgboost": xgboost_model,
                    "thresholds": results["thresholds"],
                },
                handle,
            )

    return results
