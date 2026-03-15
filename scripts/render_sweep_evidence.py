from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


MODELS = ["rule_based", "logistic_regression", "xgboost"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    aggregates = []
    for model in MODELS:
        pr_aucs = [float(row[f"{model}_pr_auc"]) for row in rows]
        f1s = [float(row[f"{model}_f1"]) for row in rows]
        event_recalls = [float(row[f"{model}_event_recall"]) for row in rows]
        false_alerts = [float(row[f"{model}_false_alerts"]) for row in rows]
        aggregates.append(
            {
                "model": model,
                "mean_pr_auc": f"{sum(pr_aucs) / len(pr_aucs):.6f}",
                "mean_f1": f"{sum(f1s) / len(f1s):.6f}",
                "mean_event_recall": f"{sum(event_recalls) / len(event_recalls):.6f}",
                "mean_false_alerts": f"{sum(false_alerts) / len(false_alerts):.6f}",
            }
        )
    return aggregates


def render_pr_auc_distribution(
    rows: list[dict[str, str]],
    output_path: Path,
    title_prefix: str,
) -> None:
    values = [[float(row[f"{model}_pr_auc"]) for row in rows] for model in MODELS]
    plt.figure(figsize=(7, 5))
    plt.boxplot(values, tick_labels=MODELS)
    plt.ylabel("PR-AUC")
    plt.title(f"{title_prefix} PR-AUC Distribution")
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close()


def render_alert_scatter(
    rows: list[dict[str, str]],
    output_path: Path,
    title_prefix: str,
) -> None:
    colors = {
        "rule_based": "#1f77b4",
        "logistic_regression": "#ff7f0e",
        "xgboost": "#2ca02c",
    }
    plt.figure(figsize=(7, 5))
    for model in MODELS:
        xs = [float(row[f"{model}_false_alerts"]) for row in rows]
        ys = [float(row[f"{model}_event_recall"]) for row in rows]
        plt.scatter(xs, ys, alpha=0.8, label=model, color=colors[model])

    plt.xlabel("False Alerts")
    plt.ylabel("Event Recall")
    plt.title(f"{title_prefix} Alert Tradeoff")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render evidence artifacts for a sweep summary.")
    parser.add_argument("--summary-csv", default="artifacts/sweeps/baseline_grid_2026_03_12/summary.csv")
    parser.add_argument("--output-dir", default="docs/evidence/baseline_grid_2026_03_12")
    parser.add_argument("--title-prefix", default="Sweep")
    args = parser.parse_args()

    rows = read_rows(Path(args.summary_csv))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregate = aggregate_rows(rows)
    write_rows(
        output_dir / "aggregate_metrics.csv",
        aggregate,
        ["model", "mean_pr_auc", "mean_f1", "mean_event_recall", "mean_false_alerts"],
    )
    render_pr_auc_distribution(
        rows,
        output_dir / "pr_auc_distribution.svg",
        title_prefix=args.title_prefix,
    )
    render_alert_scatter(
        rows,
        output_dir / "alert_tradeoff_scatter.svg",
        title_prefix=args.title_prefix,
    )

    print(f"Wrote sweep evidence to {output_dir}")


if __name__ == "__main__":
    main()
