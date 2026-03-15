from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import subprocess
from typing import Iterable

import numpy as np
import pandas as pd


TRACE_TYPES = [
    "undisturbed",
    "bursty_input",
    "bursty_input_crash",
    "stalled_input",
    "cpu_contention",
    "process_failure",
]

DEFAULT_EXCLUDED_APPS = {7, 8}


@dataclass(frozen=True)
class ExathlonTrace:
    name: str
    trace_type: str
    full_series: np.ndarray
    full_labels: np.ndarray


def parse_trace_type(trace_name: str) -> str:
    type_idx = int(trace_name.split("_")[1])
    return TRACE_TYPES[type_idx]


def _normalize_streaming_metric_name(column_name: str) -> str:
    if "StreamingMetrics" not in column_name:
        return column_name
    return column_name.replace(f'{"_".join(column_name.split("_")[1:10])}_', "")


def load_trace_frame(trace_path: Path) -> pd.DataFrame:
    if trace_path.suffix == ".zip":
        try:
            trace_df = pd.read_csv(trace_path, compression="zip")
        except Exception:
            result = subprocess.run(
                ["unzip", "-p", str(trace_path)],
                check=False,
                capture_output=True,
            )
            if not result.stdout:
                raise
            payload = result.stdout
            trace_df = pd.read_csv(BytesIO(payload))
    else:
        trace_df = pd.read_csv(trace_path)
    trace_df.index = pd.to_datetime(trace_df["t"], unit="s")
    trace_df = trace_df.drop(columns=["t"])
    trace_df.columns = [_normalize_streaming_metric_name(column) for column in trace_df.columns]
    return trace_df.reindex(sorted(trace_df.columns), axis=1)


def load_ground_truth(root_dir: Path) -> pd.DataFrame:
    csv_path = root_dir / "ground_truth.csv"
    zip_path = root_dir / "ground_truth.zip"
    if csv_path.exists():
        ground_truth = pd.read_csv(csv_path)
    elif zip_path.exists():
        try:
            ground_truth = pd.read_csv(zip_path, compression="zip")
        except Exception:
            result = subprocess.run(
                ["unzip", "-p", str(zip_path)],
                check=False,
                capture_output=True,
            )
            if not result.stdout:
                raise
            payload = result.stdout
            ground_truth = pd.read_csv(BytesIO(payload))
    else:
        raise FileNotFoundError(f"Could not find ground_truth.csv or ground_truth.zip under {root_dir}")
    for column in ["root_cause_start", "root_cause_end", "extended_effect_end"]:
        ground_truth[column] = pd.to_datetime(ground_truth[column], unit="s", errors="coerce")
    return ground_truth


def build_label_series(
    timestamps: pd.DatetimeIndex,
    trace_name: str,
    ground_truth: pd.DataFrame,
) -> pd.Series:
    labels = pd.Series(0, index=timestamps, dtype=np.int64)
    trace_events = ground_truth[ground_truth["trace_name"] == trace_name]
    if trace_events.empty:
        return labels

    for event in trace_events.itertuples():
        start = event.root_cause_start
        end = event.extended_effect_end if pd.notnull(event.extended_effect_end) else event.root_cause_end
        if pd.isna(start) or pd.isna(end):
            continue
        labels.loc[(labels.index >= start) & (labels.index <= end)] = 1
    return labels


def _resolve_apps(root_dir: Path, apps: Iterable[int] | None) -> list[int]:
    if apps is not None:
        return sorted(int(app) for app in apps)

    discovered = []
    for path in root_dir.glob("app*"):
        suffix = path.name.replace("app", "")
        if suffix.isdigit():
            app_id = int(suffix)
            if app_id not in DEFAULT_EXCLUDED_APPS:
                discovered.append(app_id)
    return sorted(discovered)


def _align_columns(trace_frames: list[pd.DataFrame], fillna_value: float) -> list[pd.DataFrame]:
    all_columns = sorted({column for frame in trace_frames for column in frame.columns})
    return [frame.reindex(columns=all_columns, fill_value=fillna_value) for frame in trace_frames]


def load_exathlon(
    root_dir: str | Path,
    apps: Iterable[int] | None = None,
    trace_types: Iterable[str] | None = None,
    resample_seconds: int = 15,
    fillna_value: float = -1.0,
) -> list[ExathlonTrace]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Exathlon root directory not found at {root}")

    ground_truth = load_ground_truth(root)
    selected_trace_types = set(trace_types) if trace_types is not None else None
    selected_apps = _resolve_apps(root, apps)

    trace_keys: list[tuple[str, str]] = []
    trace_frames: list[pd.DataFrame] = []
    trace_labels: list[pd.Series] = []
    for app_id in selected_apps:
        app_dir = root / f"app{app_id}"
        if not app_dir.exists():
            continue
        trace_paths = sorted(app_dir.glob("*.csv"))
        if not trace_paths:
            trace_paths = sorted(app_dir.glob("*.zip"))
        for trace_path in trace_paths:
            trace_name = trace_path.stem
            trace_type = parse_trace_type(trace_name)
            if selected_trace_types is not None and trace_type not in selected_trace_types:
                continue

            frame = load_trace_frame(trace_path)
            labels = build_label_series(frame.index, trace_name=trace_name, ground_truth=ground_truth)
            if resample_seconds > 1:
                rule = f"{resample_seconds}s"
                frame = frame.resample(rule).last()
                labels = labels.resample(rule).max()
            frame = frame.fillna(fillna_value)
            labels = labels.fillna(0).astype(np.int64)

            trace_keys.append((trace_name, trace_type))
            trace_frames.append(frame)
            trace_labels.append(labels)

    if not trace_frames:
        raise ValueError("No Exathlon traces were loaded.")

    aligned_frames = _align_columns(trace_frames, fillna_value=fillna_value)
    traces: list[ExathlonTrace] = []
    for (trace_name, trace_type), frame, labels in zip(trace_keys, aligned_frames, trace_labels):
        traces.append(
            ExathlonTrace(
                name=trace_name,
                trace_type=trace_type,
                full_series=frame.to_numpy(dtype=np.float32),
                full_labels=labels.to_numpy(dtype=np.int64),
            )
        )
    return traces
