from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA

from incident_forecasting.data.datasets import PreparedMachine
from incident_forecasting.data.exathlon import ExathlonTrace, load_exathlon
from incident_forecasting.data.smd import load_smd
from incident_forecasting.data.windows import (
    WindowRecord,
    build_window_records,
    build_window_records_for_split,
    split_points,
)


@dataclass
class PreparedData:
    machines: dict[str, PreparedMachine]
    split_records: dict[str, list[WindowRecord]]
    split_incident_starts: dict[str, dict[str, list[int]]]
    input_channels: int


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_smd_data(config: dict[str, Any]) -> PreparedData:
    data_cfg = config["data"]
    series_list = load_smd(
        root_dir=Path(data_cfg["root_dir"]),
        machines=data_cfg["machines"],
    )

    split_records: dict[str, list[WindowRecord]] = {"train": [], "val": [], "test": []}
    machines: dict[str, PreparedMachine] = {}
    split_incident_starts: dict[str, dict[str, list[int]]] = {
        "train": {},
        "val": {},
        "test": {},
    }

    for series in series_list:
        records, intervals, full_series = build_window_records(
            series=series,
            window_size=int(data_cfg["window_size"]),
            horizon=int(data_cfg["horizon"]),
            stride=int(data_cfg["stride"]),
            merge_gap=int(data_cfg["merge_gap"]),
            split_fractions=data_cfg["split_fractions"],
            negative_ratio_train=data_cfg["negative_ratio_train"],
            negative_ratio_val=data_cfg["negative_ratio_val"],
            negative_ratio_test=data_cfg["negative_ratio_test"],
            drop_overlapping_incidents=bool(data_cfg["drop_windows_overlapping_incidents"]),
            random_state=int(config["seed"]),
        )
        machines[series.name] = PreparedMachine(name=series.name, full_series=full_series)
        for split_name, split_values in records.items():
            split_records[split_name].extend(split_values)
            split_incident_starts[split_name][series.name] = sorted(
                {
                    int(record.target_incident_start)
                    for record in split_values
                    if record.target_incident_start is not None
                }
            )

    input_channels = next(iter(machines.values())).full_series.shape[1]
    return PreparedData(
        machines=machines,
        split_records=split_records,
        split_incident_starts=split_incident_starts,
        input_channels=input_channels,
    )


def _split_trace_groups(
    traces: list[ExathlonTrace],
    split_fractions: dict[str, float],
    random_state: int,
    shuffle_within_type: bool,
) -> dict[str, list[ExathlonTrace]]:
    grouped: dict[str, list[ExathlonTrace]] = {}
    for trace in traces:
        grouped.setdefault(trace.trace_type, []).append(trace)

    rng = np.random.default_rng(random_state)
    split_traces: dict[str, list[ExathlonTrace]] = {"train": [], "val": [], "test": []}
    for trace_type, members in grouped.items():
        ordered = sorted(members, key=lambda item: item.name)
        if shuffle_within_type:
            permutation = rng.permutation(len(ordered))
            ordered = [ordered[idx] for idx in permutation]

        if len(ordered) == 1:
            split_traces["train"].extend(ordered)
            continue
        if len(ordered) == 2:
            split_traces["train"].append(ordered[0])
            split_traces["test"].append(ordered[1])
            continue

        train_end, val_end = split_points(
            len(ordered),
            train_frac=split_fractions["train"],
            val_frac=split_fractions["val"],
        )
        split_traces["train"].extend(ordered[:train_end])
        split_traces["val"].extend(ordered[train_end:val_end])
        split_traces["test"].extend(ordered[val_end:])
    return split_traces


def _fit_global_normalizer(
    traces: list[ExathlonTrace],
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate([trace.full_series for trace in traces], axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def _apply_scaler(series: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((series - mean) / std).astype(np.float32)


def _fit_pca(train_rows: np.ndarray, n_components: int, random_state: int) -> PCA:
    return PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
    ).fit(train_rows)


def prepare_exathlon_data(config: dict[str, Any]) -> PreparedData:
    data_cfg = config["data"]
    traces = load_exathlon(
        root_dir=Path(data_cfg["root_dir"]),
        apps=data_cfg.get("apps"),
        trace_types=data_cfg.get("trace_types"),
        resample_seconds=int(data_cfg.get("resample_seconds", 15)),
        fillna_value=float(data_cfg.get("fillna_value", -1.0)),
    )

    trace_splits = _split_trace_groups(
        traces,
        split_fractions=data_cfg["split_fractions"],
        random_state=int(config["seed"]),
        shuffle_within_type=bool(data_cfg.get("shuffle_traces_within_type", False)),
    )

    scaler_train = trace_splits["train"]
    if not scaler_train:
        raise ValueError("Exathlon train split is empty after trace partitioning.")
    mean, std = _fit_global_normalizer(scaler_train)

    pca_components = data_cfg.get("pca_components")
    pca = None
    if pca_components is not None:
        train_rows = np.concatenate(
            [_apply_scaler(trace.full_series, mean, std) for trace in scaler_train],
            axis=0,
        )
        pca = _fit_pca(train_rows, n_components=int(pca_components), random_state=int(config["seed"]))

    split_records: dict[str, list[WindowRecord]] = {"train": [], "val": [], "test": []}
    machines: dict[str, PreparedMachine] = {}
    split_incident_starts: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}, "test": {}}
    negative_ratio_map = {
        "train": data_cfg["negative_ratio_train"],
        "val": data_cfg["negative_ratio_val"],
        "test": data_cfg["negative_ratio_test"],
    }

    for split_name, split_traces in trace_splits.items():
        for trace in split_traces:
            normalized = _apply_scaler(trace.full_series, mean, std)
            if pca is not None:
                normalized = pca.transform(normalized).astype(np.float32)
            machines[trace.name] = PreparedMachine(name=trace.name, full_series=normalized)
            records, intervals = build_window_records_for_split(
                name=trace.name,
                full_series=normalized,
                full_labels=trace.full_labels,
                split_name=split_name,
                window_size=int(data_cfg["window_size"]),
                horizon=int(data_cfg["horizon"]),
                stride=int(data_cfg["stride"]),
                merge_gap=int(data_cfg["merge_gap"]),
                negative_ratio=negative_ratio_map[split_name],
                drop_overlapping_incidents=bool(data_cfg["drop_windows_overlapping_incidents"]),
                random_state=int(config["seed"]),
            )
            split_records[split_name].extend(records)
            split_incident_starts[split_name][trace.name] = sorted(
                {
                    int(record.target_incident_start)
                    for record in records
                    if record.target_incident_start is not None
                }
            )

    if not machines:
        raise ValueError("No Exathlon traces produced prepared windows.")

    input_channels = next(iter(machines.values())).full_series.shape[1]
    return PreparedData(
        machines=machines,
        split_records=split_records,
        split_incident_starts=split_incident_starts,
        input_channels=input_channels,
    )


def prepare_data(config: dict[str, Any]) -> PreparedData:
    dataset = str(config.get("data", {}).get("dataset", "smd")).lower()
    if dataset == "smd":
        return prepare_smd_data(config)
    if dataset == "exathlon":
        return prepare_exathlon_data(config)
    raise ValueError(f"Unsupported dataset: {dataset}")
