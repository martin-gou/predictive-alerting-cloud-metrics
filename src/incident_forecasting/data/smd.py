from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class MachineSeries:
    name: str
    train: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray

    @property
    def train_length(self) -> int:
        return int(self.train.shape[0])

    @property
    def full_length(self) -> int:
        return int(self.train.shape[0] + self.test.shape[0])

    def normalized_full_series(self, eps: float = 1e-6) -> np.ndarray:
        mean = self.train.mean(axis=0)
        std = self.train.std(axis=0)
        std = np.where(std < eps, 1.0, std)
        full = np.concatenate([self.train, self.test], axis=0)
        return (full - mean) / std

    def full_labels(self) -> np.ndarray:
        zeros = np.zeros(self.train_length, dtype=np.int64)
        return np.concatenate([zeros, self.test_labels.astype(np.int64)], axis=0)


def _load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=np.float32)


def load_smd(root_dir: str | Path, machines: Iterable[str] | None = None) -> list[MachineSeries]:
    root = Path(root_dir)
    train_dir = root / "train"
    test_dir = root / "test"
    label_dir = root / "test_label"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"SMD train directory not found at {train_dir}. "
            "Run scripts/download_smd.py first."
        )

    selected = set(machines) if machines else None
    machine_files = sorted(path for path in train_dir.glob("*.txt"))
    series_list: list[MachineSeries] = []

    for train_file in machine_files:
        name = train_file.stem
        if selected is not None and name not in selected:
            continue

        test_file = test_dir / train_file.name
        label_file = label_dir / train_file.name
        if not test_file.exists() or not label_file.exists():
            raise FileNotFoundError(f"Missing test or label file for {name}")

        train = _load_matrix(train_file)
        test = _load_matrix(test_file)
        labels = np.loadtxt(label_file, delimiter=",", dtype=np.int64)
        labels = np.atleast_1d(labels).astype(np.int64)
        if test.shape[0] != labels.shape[0]:
            raise ValueError(f"Label length mismatch for {name}")

        series_list.append(MachineSeries(name=name, train=train, test=test, test_labels=labels))

    if not series_list:
        raise ValueError("No SMD machines were loaded.")

    return series_list
