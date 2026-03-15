from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from incident_forecasting.data.windows import WindowRecord

if TYPE_CHECKING:
    from incident_forecasting.data.datasets import PreparedMachine

NUM_STAT_TOKENS = 7


def _slopes(window: np.ndarray) -> np.ndarray:
    time_index = np.arange(window.shape[0], dtype=np.float32)
    centered_time = time_index - time_index.mean()
    denom = np.square(centered_time).sum()
    centered_window = window - window.mean(axis=0, keepdims=True)
    return (centered_time[:, None] * centered_window).sum(axis=0) / max(denom, 1.0)


def extract_window_feature_tokens(window: np.ndarray) -> np.ndarray:
    first = window[0]
    last = window[-1]
    stats = [
        window.mean(axis=0),
        window.std(axis=0),
        window.min(axis=0),
        window.max(axis=0),
        last,
        last - first,
        _slopes(window),
    ]
    return np.stack(stats, axis=0).astype(np.float32)


def extract_window_features(window: np.ndarray) -> np.ndarray:
    return extract_window_feature_tokens(window).reshape(-1).astype(np.float32)


def build_feature_matrix(
    machines: dict[str, PreparedMachine],
    records: list[WindowRecord],
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_rows: list[np.ndarray] = []
    labels: list[int] = []
    end_indices: list[int] = []

    for record in records:
        machine = machines[record.machine]
        start_idx = record.end_idx - window_size + 1
        window = machine.full_series[start_idx : record.end_idx + 1]
        feature_rows.append(extract_window_features(window))
        labels.append(record.label)
        end_indices.append(record.end_idx)

    return (
        np.stack(feature_rows, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(end_indices, dtype=np.int64),
    )
