from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_pr_curve(predictions_dir: Path, metrics_rows: list[dict[str, str]], output_path: Path) -> None:
    plt.figure(figsize=(7, 5))
    for row in metrics_rows:
        model = row["model"]
        prediction_rows = read_rows(predictions_dir / f"{model}_test.csv")
        y_true = np.asarray([int(item["label"]) for item in prediction_rows], dtype=np.int64)
        scores = np.asarray([float(item["score"]) for item in prediction_rows], dtype=np.float64)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        plt.plot(recall, precision, label=f"{model} (AP={float(row['pr_auc']):.4f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test Precision-Recall Curves")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close()


def render_alert_tradeoff(metrics_rows: list[dict[str, str]], output_path: Path) -> None:
    plt.figure(figsize=(7, 5))
    for row in metrics_rows:
        x = float(row["false_alerts"])
        y = float(row["event_recall"])
        plt.scatter(x, y, s=90)
        plt.annotate(row["model"], (x, y), xytext=(5, 5), textcoords="offset points")

    plt.xlabel("False Alerts")
    plt.ylabel("Event Recall")
    plt.title("Alerting Tradeoff on Test Split")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render evidence artifacts for a baseline run.")
    parser.add_argument("--experiment-dir", default="artifacts/baselines")
    parser.add_argument("--output-dir", default="docs/evidence/baselines_default")
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir)
    metrics_csv = experiment_dir / "model_metrics.csv"
    predictions_dir = experiment_dir / "predictions"

    metrics_rows = read_rows(metrics_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(metrics_csv, output_dir / "model_metrics.csv")

    render_pr_curve(predictions_dir, metrics_rows, output_dir / "test_pr_curve.svg")
    render_alert_tradeoff(metrics_rows, output_dir / "alert_tradeoff.svg")

    print(f"Wrote baseline evidence to {output_dir}")


if __name__ == "__main__":
    main()
