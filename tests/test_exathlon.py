from __future__ import annotations

from pathlib import Path

from incident_forecasting.data.exathlon import load_exathlon


def test_load_exathlon_builds_trace_labels(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    app_dir = root / "app1"
    app_dir.mkdir(parents=True)

    (root / "ground_truth.csv").write_text(
        "\n".join(
            [
                "trace_name,trace_type,anomaly_type,anomaly_details,root_cause_start,root_cause_end,extended_effect_end",
                "1_1_100_1,bursty_input,bursty_input,,2,3,",
            ]
        ),
        encoding="utf-8",
    )
    (app_dir / "1_1_100_1.csv").write_text(
        "\n".join(
            [
                "t,metric_a,metric_b",
                "1,0.0,10.0",
                "2,1.0,11.0",
                "3,2.0,12.0",
                "4,3.0,13.0",
            ]
        ),
        encoding="utf-8",
    )

    traces = load_exathlon(root_dir=root, apps=[1], resample_seconds=1)

    assert len(traces) == 1
    trace = traces[0]
    assert trace.name == "1_1_100_1"
    assert trace.trace_type == "bursty_input"
    assert trace.full_series.shape == (4, 2)
    assert trace.full_labels.tolist() == [0, 1, 1, 0]
