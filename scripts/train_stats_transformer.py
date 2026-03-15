from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

from incident_forecasting.config import load_config
from incident_forecasting.data.datasets import WindowStatTokenDataset
from incident_forecasting.evaluation.metrics import classification_metrics
from incident_forecasting.experiments.baseline_runner import (
    grouped_event_metrics,
    save_prediction_rows,
    select_threshold,
)
from incident_forecasting.models.transformer import TransformerClassifier
from incident_forecasting.pipeline import prepare_data, set_global_seed
from incident_forecasting.training_utils import build_binary_criterion, build_train_loader


def predict_scores(model, loader, device):
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            logits = model(features)
            scores = torch.sigmoid(logits).cpu().numpy()
            all_scores.append(scores)
            all_labels.append(labels.numpy())
    return np.concatenate(all_scores), np.concatenate(all_labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Transformer encoder on window statistics.")
    parser.add_argument("--config", default="configs/exathlon_stats_transformer_ranking.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_global_seed(int(config["seed"]))
    prepared = prepare_data(config)
    window_size = int(config["data"]["window_size"])
    model_cfg = config["training"]["transformer"]
    output_subdir = model_cfg.get("output_subdir", "stats_transformer")

    train_dataset = WindowStatTokenDataset(prepared.machines, prepared.split_records["train"], window_size)
    val_dataset = WindowStatTokenDataset(prepared.machines, prepared.split_records["val"], window_size)
    test_dataset = WindowStatTokenDataset(prepared.machines, prepared.split_records["test"], window_size)

    train_labels = np.asarray([record.label for record in prepared.split_records["train"]], dtype=np.int64)
    train_loader = build_train_loader(
        train_dataset,
        labels=train_labels,
        batch_size=int(model_cfg["batch_size"]),
        num_workers=int(model_cfg["num_workers"]),
        balanced_sampling=bool(model_cfg.get("balanced_sampling", False)),
    )
    val_loader = DataLoader(val_dataset, batch_size=int(model_cfg["batch_size"]), shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=int(model_cfg["batch_size"]), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerClassifier(
        input_channels=prepared.input_channels,
        d_model=int(model_cfg["d_model"]),
        nhead=int(model_cfg["nhead"]),
        num_layers=int(model_cfg["num_layers"]),
        dim_feedforward=int(model_cfg["dim_feedforward"]),
        dropout=float(model_cfg["dropout"]),
        pooling=str(model_cfg.get("pooling", "mean")),
    ).to(device)

    positives = max(float(train_labels.sum()), 1.0)
    negatives = max(float((train_labels == 0).sum()), 1.0)
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)

    criterion = build_binary_criterion(
        loss_name=str(model_cfg.get("loss", "bce")),
        pos_weight=pos_weight,
        focal_gamma=float(model_cfg.get("focal_gamma", 2.0)),
        focal_alpha=model_cfg.get("focal_alpha"),
    )
    optimizer = AdamW(
        model.parameters(),
        lr=float(model_cfg["learning_rate"]),
        weight_decay=float(model_cfg["weight_decay"]),
    )

    best_state = None
    best_val_ap = -1.0
    epochs_without_improvement = 0
    for epoch in range(int(model_cfg["epochs"])):
        model.train()
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        val_scores, val_labels = predict_scores(model, val_loader, device)
        val_ap = average_precision_score(val_labels, val_scores)
        print(f"epoch={epoch + 1} val_pr_auc={val_ap:.4f}", flush=True)
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(model_cfg["patience"]):
                break

    if best_state is None:
        raise RuntimeError("StatsTransformer training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    val_scores, val_labels = predict_scores(model, val_loader, device)
    test_scores, test_labels = predict_scores(model, test_loader, device)
    threshold = select_threshold(
        val_labels,
        val_scores,
        val_records=prepared.split_records["val"],
        config=config,
        incident_starts_by_machine=prepared.split_incident_starts["val"],
    )
    classification = classification_metrics(test_labels, test_scores, threshold=threshold)
    event_level = grouped_event_metrics(
        prepared.split_records["test"],
        test_scores,
        threshold=threshold,
        incident_starts_by_machine=prepared.split_incident_starts["test"],
        horizon=int(config["data"]["horizon"]),
        cooldown=int(config["evaluation"]["cooldown_steps"]),
    )

    metrics_payload = {
        "pr_auc": classification.pr_auc,
        "roc_auc": classification.roc_auc,
        "precision": classification.precision,
        "recall": classification.recall,
        "f1": classification.f1,
        "threshold": classification.threshold,
        "train_windows": len(prepared.split_records["train"]),
        "val_windows": len(prepared.split_records["val"]),
        "test_windows": len(prepared.split_records["test"]),
        "val_incidents": int(sum(len(v) for v in prepared.split_incident_starts["val"].values())),
        "test_incidents": int(sum(len(v) for v in prepared.split_incident_starts["test"].values())),
        **event_level,
    }
    print(json.dumps(metrics_payload, indent=2), flush=True)

    output_dir = Path(config["training"]["output_dir"]) / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_prediction_rows(
        output_dir,
        model_name="stats_transformer",
        split_name="val",
        records=prepared.split_records["val"],
        scores=val_scores,
        threshold=threshold,
    )
    save_prediction_rows(
        output_dir,
        model_name="stats_transformer",
        split_name="test",
        records=prepared.split_records["test"],
        scores=test_scores,
        threshold=threshold,
    )
    torch.save(best_state, output_dir / "model.pt")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)


if __name__ == "__main__":
    main()
