from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def render_per_run_tradeoff(rows: list[dict[str, str]], output_path: Path) -> None:
    run_names = sorted({row["run_name"] for row in rows})
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    colors = {
        "f1": "#1b9e77",
        "precision_floor_001": "#d95f02",
        "precision_floor_005": "#7570b3",
        "false_alert_budget_20": "#e7298a",
        "false_alert_budget_100": "#66a61e",
        "false_alert_budget_300": "#e6ab02",
    }

    for axis, run_name in zip(axes, run_names):
        subset = [row for row in rows if row["run_name"] == run_name]
        for row in subset:
            x = float(row["false_alerts"])
            y = float(row["event_recall"])
            policy = row["policy_name"]
            axis.scatter(x, y, s=90, color=colors.get(policy, "#333333"))
            axis.annotate(policy, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        axis.set_title(run_name)
        axis.set_xlabel("False Alerts")
        axis.set_ylabel("Event Recall")
        axis.grid(alpha=0.2)

    for axis in axes[len(run_names) :]:
        axis.axis("off")

    fig.suptitle("Saved-Prediction Threshold Policy Tradeoff")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close(fig)


def render_focus_panel(rows: list[dict[str, str]], output_path: Path) -> None:
    focus_runs = ["lstm_120_20", "xgboost_120_20", "transformer_120_20"]
    policies = [
        "f1",
        "precision_floor_001",
        "precision_floor_005",
        "false_alert_budget_20",
        "false_alert_budget_100",
        "false_alert_budget_300",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for axis, run_name in zip(axes, focus_runs):
        subset = {row["policy_name"]: row for row in rows if row["run_name"] == run_name}
        event_values = [float(subset[policy]["event_recall"]) for policy in policies]
        false_values = [float(subset[policy]["false_alerts"]) for policy in policies]

        axis.plot(policies, event_values, marker="o", label="Event Recall", color="#1b9e77")
        axis2 = axis.twinx()
        axis2.plot(policies, false_values, marker="s", label="False Alerts", color="#d95f02")
        axis.set_title(run_name)
        axis.tick_params(axis="x", rotation=35, labelsize=8)
        axis.set_ylabel("Event Recall")
        axis2.set_ylabel("False Alerts")
        axis.grid(alpha=0.2)

    fig.suptitle("Policy Sensitivity on the Ranking-Oriented Exathlon Candidate")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format="svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render evidence for saved policy comparison experiments.")
    parser.add_argument("--summary-csv", default="artifacts/sweeps/exathlon_saved_policy_compare_2026_03_14/summary.csv")
    parser.add_argument("--output-dir", default="docs/evidence/exathlon_saved_policy_compare_2026_03_14")
    args = parser.parse_args()

    rows = read_rows(Path(args.summary_csv))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    render_per_run_tradeoff(rows, output_dir / "policy_tradeoff_grid.svg")
    render_focus_panel(rows, output_dir / "ranking_candidate_policy_sensitivity.svg")
    print(f"Wrote saved policy comparison evidence to {output_dir}")


if __name__ == "__main__":
    main()
