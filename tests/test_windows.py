from __future__ import annotations

import numpy as np

from incident_forecasting.data.smd import MachineSeries
from incident_forecasting.data.windows import anomaly_labels_to_intervals, build_window_records


def test_anomaly_labels_to_intervals_merges_small_gaps() -> None:
    labels = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=np.int64)
    intervals = anomaly_labels_to_intervals(labels, merge_gap=1)
    assert [(interval.start, interval.end) for interval in intervals] == [(1, 4), (7, 8)]


def test_build_window_records_creates_future_incident_labels() -> None:
    train = np.zeros((4, 2), dtype=np.float32)
    test = np.zeros((6, 2), dtype=np.float32)
    labels = np.array([0, 0, 1, 1, 0, 0], dtype=np.int64)
    series = MachineSeries(name="machine-1", train=train, test=test, test_labels=labels)

    splits, intervals, _ = build_window_records(
        series=series,
        window_size=3,
        horizon=2,
        stride=1,
        merge_gap=0,
        split_fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        negative_ratio_train=None,
        negative_ratio_val=None,
        negative_ratio_test=None,
        drop_overlapping_incidents=True,
        random_state=42,
    )

    assert [(interval.start, interval.end) for interval in intervals] == [(6, 7)]
    all_records = splits["train"] + splits["val"] + splits["test"]
    assert any(record.label == 1 for record in all_records)
    assert all(record.end_idx < 6 for record in all_records if record.label == 1)
    assert {record.target_incident_start for record in all_records if record.label == 1} == {6}
