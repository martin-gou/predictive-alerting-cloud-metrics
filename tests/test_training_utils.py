from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import TensorDataset, WeightedRandomSampler

from incident_forecasting.training_utils import BinaryFocalLoss, build_train_loader


def test_binary_focal_loss_returns_finite_scalar() -> None:
    criterion = BinaryFocalLoss(gamma=2.0, alpha=0.75)
    logits = torch.tensor([0.2, -1.3, 2.1], dtype=torch.float32)
    targets = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    loss = criterion(logits, targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0


def test_build_train_loader_can_enable_balanced_sampling() -> None:
    dataset = TensorDataset(torch.randn(10, 4), torch.zeros(10))
    labels = np.asarray([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    loader = build_train_loader(
        dataset,
        labels=labels,
        batch_size=4,
        num_workers=0,
        balanced_sampling=True,
    )
    assert isinstance(loader.sampler, WeightedRandomSampler)
