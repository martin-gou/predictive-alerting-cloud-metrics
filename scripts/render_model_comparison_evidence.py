from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve


MODEL_SPECS = [
    {
        "key": "rule_based",
        "label": "Rule-Based",
        "family": "rule",
        "metrics_source": "baseline_csv",
        "prediction_path": "baselines/predictions/rule_based_test.csv",
    },
    {
        "key": "logistic_regression",
        "label": "Logistic Regression",
        "family": "baseline",
        "metrics_source": "baseline_csv",
        "prediction_path": "baselines/predictions/logistic_regression_test.csv",
    },
    {
        "key": "xgboost",
        "label": "XGBoost",
        "family": "baseline",
        "metrics_source": "baseline_csv",
        "prediction_path": "baselines/predictions/xgboost_test.csv",
    },
    {
        "key": "tcn",
        "label": "TCN",
        "family": "deep",
        "metrics_source": "json",
        "metrics_path": "tcn/metrics.json",
        "prediction_path": "tcn/predictions/tcn_test.csv",
    },
    {
        "key": "lstm",
        "label": "LSTM",
        "family": "deep",
        "metrics_source": "json",
        "metrics_path": "lstm/metrics.json",
        "prediction_path": "lstm/predictions/lstm_test.csv",
    },
    {
        "key": "transformer",
        "label": "Transformer",
        "family": "deep",
        "metrics_source": "json",
        "metrics_path": "transformer/metrics.json",
        "prediction_path": "transformer/predictions/transformer_test.csv",
    },
]

MODEL_ORDER = [spec["key"] for spec in MODEL_SPECS]

BAR_COLORS = {
    "rule": "#6c757d",
    "baseline": "#2c7fb8",
    "deep": "#d95f0e",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_baseline_metrics(experiment_dir: Path) -> dict[str, dict[str, str]]:
    rows = read_rows(experiment_dir / "baselines" / "model_metrics.csv")
    return {row["model"]: row for row in rows}


def optional_metric(raw: dict[str, str | float | int], key: str) -> str:
    value = raw.get(key)
    if value in {None, ""}:
        return ""
    return f"{float(value):.6f}"


def load_model_metrics(experiment_dir: Path) -> list[dict[str, str]]:
    baseline_metrics = load_baseline_metrics(experiment_dir)
    rows: list[dict[str, str]] = []

    for spec in MODEL_SPECS:
        if spec["metrics_source"] == "baseline_csv":
            raw = baseline_metrics[spec["key"]]
        else:
            metrics_path = experiment_dir / spec["metrics_path"]
            if not metrics_path.exists():
                continue
            with metrics_path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)

        rows.append(
            {
                "model": spec["key"],
                "label": spec["label"],
                "family": spec["family"],
                "pr_auc": f"{float(raw['pr_auc']):.6f}",
                "roc_auc": f"{float(raw['roc_auc']):.6f}",
                "precision": f"{float(raw['precision']):.6f}",
                "recall": f"{float(raw['recall']):.6f}",
                "f1": f"{float(raw['f1']):.6f}",
                "threshold": f"{float(raw['threshold']):.6f}",
                "event_recall": f"{float(raw['event_recall']):.6f}",
                "mean_lead_time": optional_metric(raw, "mean_lead_time"),
                "median_lead_time": optional_metric(raw, "median_lead_time"),
                "false_alerts": str(int(raw["false_alerts"])),
                "total_alerts": str(int(raw["total_alerts"])),
                "alerts_per_incident": f"{float(raw['alerts_per_incident']):.6f}",
            }
        )

    return rows


def load_prediction_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = read_rows(path)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    return labels, scores


def render_pr_curve(
    experiment_dir: Path,
    metrics_rows: list[dict[str, str]],
    output_path: Path,
    title_prefix: str,
) -> None:
    available_models = {row["model"] for row in metrics_rows}
    plt.figure(figsize=(7.5, 5.5))
    for spec in MODEL_SPECS:
        if spec["key"] not in available_models:
            continue
        prediction_path = experiment_dir / spec["prediction_path"]
        labels, scores = load_prediction_arrays(prediction_path)
        precision, recall, _ = precision_recall_curve(labels, scores)
        row = next(item for item in metrics_rows if item["model"] == spec["key"])
        plt.plot(recall, precision, label=f"{spec['label']} (AP={float(row['pr_auc']):.4f})")

    reference_spec = next(spec for spec in MODEL_SPECS if spec["key"] in available_models)
    positive_rate = load_prediction_arrays(experiment_dir / reference_spec["prediction_path"])[0].mean()
    plt.axhline(positive_rate, linestyle="--", color="#999999", linewidth=1, label="Positive rate")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{title_prefix} Precision-Recall Curves")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close()


def render_alert_tradeoff(
    metrics_rows: list[dict[str, str]],
    output_path: Path,
    title_prefix: str,
) -> None:
    plt.figure(figsize=(7.5, 5.5))
    for row in metrics_rows:
        color = BAR_COLORS[row["family"]]
        x = float(row["false_alerts"])
        y = float(row["event_recall"])
        plt.scatter(x, y, s=110, color=color)
        plt.annotate(row["label"], (x, y), xytext=(6, 5), textcoords="offset points", fontsize=8)

    plt.xlabel("False Alerts")
    plt.ylabel("Event Recall")
    plt.title(f"{title_prefix} Alert Tradeoff")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close()


def render_metric_panels(
    metrics_rows: list[dict[str, str]],
    output_path: Path,
    title_prefix: str,
) -> None:
    rows = sorted(metrics_rows, key=lambda row: MODEL_ORDER.index(row["model"]))
    labels = [row["label"] for row in rows]
    pr_values = [float(row["pr_auc"]) for row in rows]
    f1_values = [float(row["f1"]) for row in rows]
    event_values = [float(row["event_recall"]) for row in rows]
    colors = [BAR_COLORS[row["family"]] for row in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    panels = [
        ("PR-AUC", pr_values),
        ("F1", f1_values),
        ("Event Recall", event_values),
    ]

    for axis, (title, values) in zip(axes, panels):
        axis.bar(labels, values, color=colors)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=35, labelsize=8)
        axis.grid(axis="y", alpha=0.2)
        for idx, value in enumerate(values):
            axis.text(idx, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(f"{title_prefix} Top-Line Comparison")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render evidence artifacts for a shared model comparison experiment.")
    parser.add_argument("--experiment-dir", default="artifacts/model_comparison_2026_03_14")
    parser.add_argument("--output-dir", default="docs/evidence/model_comparison_2026_03_14")
    parser.add_argument("--title-prefix", default="Model Comparison")
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows = load_model_metrics(experiment_dir)
    write_rows(
        output_dir / "all_model_metrics.csv",
        metrics_rows,
        [
            "model",
            "label",
            "family",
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
        ],
    )

    available_models = {row["model"] for row in metrics_rows}
    for spec in MODEL_SPECS:
        if spec["key"] not in available_models:
            continue
        source = experiment_dir / spec["prediction_path"]
        destination = output_dir / "predictions" / Path(spec["prediction_path"]).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    render_pr_curve(
        experiment_dir,
        metrics_rows,
        output_dir / "test_pr_curve.svg",
        title_prefix=args.title_prefix,
    )
    render_alert_tradeoff(
        metrics_rows,
        output_dir / "alert_tradeoff.svg",
        title_prefix=args.title_prefix,
    )
    render_metric_panels(
        metrics_rows,
        output_dir / "metric_panels.svg",
        title_prefix=args.title_prefix,
    )

    print(f"Wrote model comparison evidence to {output_dir}")


if __name__ == "__main__":
    main()
