from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from incident_forecasting.data.windows import WindowRecord
from incident_forecasting.features.window_stats import extract_window_feature_tokens


@dataclass(frozen=True)
class PreparedMachine:
    name: str
    full_series: np.ndarray


class WindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        machines: dict[str, PreparedMachine],
        records: list[WindowRecord],
        window_size: int,
    ) -> None:
        self.machines = machines
        self.records = records
        self.window_size = window_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        machine = self.machines[record.machine]
        end_idx = record.end_idx
        start_idx = end_idx - self.window_size + 1
        window = machine.full_series[start_idx : end_idx + 1]
        features = torch.from_numpy(window.T.astype(np.float32))
        label = torch.tensor(record.label, dtype=torch.float32)
        return features, label


class WindowStatTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        machines: dict[str, PreparedMachine],
        records: list[WindowRecord],
        window_size: int,
    ) -> None:
        self.machines = machines
        self.records = records
        self.window_size = window_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        machine = self.machines[record.machine]
        end_idx = record.end_idx
        start_idx = end_idx - self.window_size + 1
        window = machine.full_series[start_idx : end_idx + 1]
        tokens = extract_window_feature_tokens(window)
        features = torch.from_numpy(tokens.T.astype(np.float32))
        label = torch.tensor(record.label, dtype=torch.float32)
        return features, label
