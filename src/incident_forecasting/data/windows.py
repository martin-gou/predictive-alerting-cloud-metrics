from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from incident_forecasting.data.smd import MachineSeries


@dataclass(frozen=True)
class IncidentInterval:
    start: int
    end: int


@dataclass(frozen=True)
class WindowRecord:
    machine: str
    end_idx: int
    label: int
    split: str
    target_incident_start: int | None = None


def anomaly_labels_to_intervals(labels: np.ndarray, merge_gap: int = 0) -> list[IncidentInterval]:
    labels = np.asarray(labels, dtype=np.int64)
    positive = np.flatnonzero(labels > 0)
    if positive.size == 0:
        return []

    intervals: list[IncidentInterval] = []
    start = int(positive[0])
    prev = start
    for idx in positive[1:]:
        idx = int(idx)
        if idx - prev > merge_gap + 1:
            intervals.append(IncidentInterval(start=start, end=prev))
            start = idx
        prev = idx
    intervals.append(IncidentInterval(start=start, end=prev))
    return intervals


def window_overlaps_incident(start_idx: int, end_idx: int, intervals: Iterable[IncidentInterval]) -> bool:
    for interval in intervals:
        if start_idx <= interval.end and interval.start <= end_idx:
            return True
    return False


def future_incident_start(end_idx: int, intervals: Iterable[IncidentInterval], horizon: int) -> int | None:
    future_start = end_idx + 1
    future_end = end_idx + horizon
    for interval in intervals:
        if future_start <= interval.start <= future_end:
            return interval.start
    return None


def split_points(size: int, train_frac: float, val_frac: float) -> tuple[int, int]:
    train_end = int(size * train_frac)
    val_end = train_end + int(size * val_frac)
    train_end = max(1, min(train_end, size))
    val_end = max(train_end + 1, min(val_end, size))
    return train_end, val_end


def _downsample_records(
    records: list[WindowRecord],
    negative_ratio: int | None,
    rng: np.random.Generator,
) -> list[WindowRecord]:
    if negative_ratio is None:
        return records

    positives = [record for record in records if record.label == 1]
    negatives = [record for record in records if record.label == 0]
    if not positives or not negatives:
        return records

    keep_negatives = min(len(negatives), len(positives) * negative_ratio)
    negative_indices = rng.choice(len(negatives), size=keep_negatives, replace=False)
    sampled = positives + [negatives[idx] for idx in np.sort(negative_indices)]
    sampled.sort(key=lambda record: record.end_idx)
    return sampled


def build_window_records(
    series: MachineSeries,
    window_size: int,
    horizon: int,
    stride: int,
    merge_gap: int,
    split_fractions: dict[str, float],
    negative_ratio_train: int | None,
    negative_ratio_val: int | None,
    negative_ratio_test: int | None,
    drop_overlapping_incidents: bool,
    random_state: int,
) -> tuple[dict[str, list[WindowRecord]], list[IncidentInterval], np.ndarray]:
    full_series = series.normalized_full_series()
    full_labels = series.full_labels()
    intervals = anomaly_labels_to_intervals(full_labels, merge_gap=merge_gap)
    candidate_records: list[WindowRecord] = []

    first_end_idx = max(window_size - 1, series.train_length - 1)
    last_end_idx = series.full_length - horizon - 1
    for end_idx in range(first_end_idx, last_end_idx + 1, stride):
        start_idx = end_idx - window_size + 1
        if drop_overlapping_incidents and window_overlaps_incident(start_idx, end_idx, intervals):
            continue

        target_incident_start = future_incident_start(end_idx, intervals, horizon)
        label = 1 if target_incident_start is not None else 0
        candidate_records.append(
            WindowRecord(
                machine=series.name,
                end_idx=end_idx,
                label=label,
                split="",
                target_incident_start=target_incident_start,
            )
        )

    if len(candidate_records) < 3:
        raise ValueError(f"Not enough candidate windows for {series.name}")

    train_end, val_end = split_points(
        len(candidate_records),
        train_frac=split_fractions["train"],
        val_frac=split_fractions["val"],
    )
    split_map = {
        "train": candidate_records[:train_end],
        "val": candidate_records[train_end:val_end],
        "test": candidate_records[val_end:],
    }

    rng = np.random.default_rng(random_state)
    negative_ratio_map = {
        "train": negative_ratio_train,
        "val": negative_ratio_val,
        "test": negative_ratio_test,
    }
    final_splits: dict[str, list[WindowRecord]] = {}
    for split_name, records in split_map.items():
        with_labels = [
            WindowRecord(
                machine=record.machine,
                end_idx=record.end_idx,
                label=record.label,
                split=split_name,
                target_incident_start=record.target_incident_start,
            )
            for record in records
        ]
        final_splits[split_name] = _downsample_records(
            with_labels,
            negative_ratio=negative_ratio_map[split_name],
            rng=rng,
        )

    return final_splits, intervals, full_series


def build_window_records_for_split(
    name: str,
    full_series: np.ndarray,
    full_labels: np.ndarray,
    split_name: str,
    window_size: int,
    horizon: int,
    stride: int,
    merge_gap: int,
    negative_ratio: int | None,
    drop_overlapping_incidents: bool,
    random_state: int,
) -> tuple[list[WindowRecord], list[IncidentInterval]]:
    intervals = anomaly_labels_to_intervals(full_labels, merge_gap=merge_gap)
    candidate_records: list[WindowRecord] = []

    first_end_idx = window_size - 1
    last_end_idx = len(full_series) - horizon - 1
    for end_idx in range(first_end_idx, last_end_idx + 1, stride):
        start_idx = end_idx - window_size + 1
        if drop_overlapping_incidents and window_overlaps_incident(start_idx, end_idx, intervals):
            continue

        target_incident_start = future_incident_start(end_idx, intervals, horizon)
        candidate_records.append(
            WindowRecord(
                machine=name,
                end_idx=end_idx,
                label=1 if target_incident_start is not None else 0,
                split=split_name,
                target_incident_start=target_incident_start,
            )
        )

    rng = np.random.default_rng(random_state)
    final_records = _downsample_records(candidate_records, negative_ratio=negative_ratio, rng=rng)
    return final_records, intervals


def incident_starts(intervals: Iterable[IncidentInterval]) -> list[int]:
    return [interval.start for interval in intervals]
