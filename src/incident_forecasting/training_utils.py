from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler


class BinaryFocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = None,
        pos_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = alpha
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )
        probabilities = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probabilities, 1 - probabilities)
        focal_factor = torch.pow(1 - pt, self.gamma)
        loss = bce * focal_factor

        if self.alpha is not None:
            alpha_t = torch.where(
                targets == 1,
                torch.full_like(targets, float(self.alpha)),
                torch.full_like(targets, 1.0 - float(self.alpha)),
            )
            loss = loss * alpha_t

        return loss.mean()


def build_train_loader(
    dataset,
    labels: np.ndarray,
    batch_size: int,
    num_workers: int,
    balanced_sampling: bool = False,
) -> DataLoader:
    if balanced_sampling:
        class_counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
        class_counts = np.where(class_counts <= 0.0, 1.0, class_counts)
        sample_weights = np.where(labels == 1, 1.0 / class_counts[1], 1.0 / class_counts[0])
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(labels),
            replacement=True,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )


def build_binary_criterion(
    loss_name: str,
    pos_weight: torch.Tensor,
    focal_gamma: float = 2.0,
    focal_alpha: float | None = None,
) -> nn.Module:
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_name == "focal":
        return BinaryFocalLoss(gamma=focal_gamma, alpha=focal_alpha, pos_weight=pos_weight)
    raise ValueError(f"Unsupported loss: {loss_name}")
