from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


@dataclass(frozen=True)
class ClassificationMetrics:
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    threshold: float


@dataclass(frozen=True)
class EventMetrics:
    event_recall: float
    mean_lead_time: float | None
    median_lead_time: float | None
    false_alerts: int
    total_alerts: int
    alerts_per_incident: float


def choose_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    policy: str,
    min_precision: float | None = None,
) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.5

    candidate_thresholds = thresholds
    candidate_precisions = precisions[:-1]
    candidate_recalls = recalls[:-1]
    f1_scores = 2 * candidate_precisions * candidate_recalls / np.clip(
        candidate_precisions + candidate_recalls,
        1e-8,
        None,
    )

    if policy == "precision_floor" and min_precision is not None:
        valid = np.flatnonzero(candidate_precisions >= min_precision)
        if valid.size == 0:
            return float(candidate_thresholds[np.argmax(candidate_precisions)])
        valid_f1 = f1_scores[valid]
        return float(candidate_thresholds[valid[np.argmax(valid_f1)]])

    return float(candidate_thresholds[np.argmax(f1_scores)])


def candidate_thresholds(scores: np.ndarray, max_candidates: int = 200) -> np.ndarray:
    unique_scores = np.unique(np.asarray(scores, dtype=np.float64))
    if unique_scores.size <= max_candidates:
        return unique_scores

    quantiles = np.linspace(0.0, 1.0, num=max_candidates)
    return np.unique(np.quantile(unique_scores, quantiles))


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> ClassificationMetrics:
    predictions = (scores >= threshold).astype(np.int64)
    precision = float(((predictions == 1) & (y_true == 1)).sum() / max((predictions == 1).sum(), 1))
    recall = float(((predictions == 1) & (y_true == 1)).sum() / max((y_true == 1).sum(), 1))
    return ClassificationMetrics(
        pr_auc=float(average_precision_score(y_true, scores)),
        roc_auc=float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.5,
        precision=precision,
        recall=recall,
        f1=float(f1_score(y_true, predictions, zero_division=0)),
        threshold=float(threshold),
    )


def apply_cooldown(alert_end_indices: Iterable[int], cooldown_steps: int) -> list[int]:
    alerts = sorted(int(idx) for idx in alert_end_indices)
    if cooldown_steps <= 0:
        return alerts

    filtered: list[int] = []
    next_allowed = -1
    for alert_idx in alerts:
        if alert_idx < next_allowed:
            continue
        filtered.append(alert_idx)
        next_allowed = alert_idx + cooldown_steps
    return filtered


def event_metrics(
    alert_end_indices: Iterable[int],
    incident_starts: Iterable[int],
    horizon: int,
) -> EventMetrics:
    alerts = sorted(int(idx) for idx in alert_end_indices)
    starts = sorted(int(idx) for idx in incident_starts)
    if not starts:
        return EventMetrics(
            event_recall=0.0,
            mean_lead_time=None,
            median_lead_time=None,
            false_alerts=len(alerts),
            total_alerts=len(alerts),
            alerts_per_incident=0.0,
        )

    lead_times: list[int] = []
    recovered = 0
    for start in starts:
        valid_alerts = [alert for alert in alerts if start - horizon <= alert <= start - 1]
        if valid_alerts:
            recovered += 1
            lead_times.append(start - min(valid_alerts))

    false_alerts = 0
    for alert in alerts:
        if not any(alert + 1 <= start <= alert + horizon for start in starts):
            false_alerts += 1

    return EventMetrics(
        event_recall=float(recovered / len(starts)),
        mean_lead_time=float(np.mean(lead_times)) if lead_times else None,
        median_lead_time=float(np.median(lead_times)) if lead_times else None,
        false_alerts=false_alerts,
        total_alerts=len(alerts),
        alerts_per_incident=float(len(alerts) / len(starts)),
    )


def metrics_to_dict(classification: ClassificationMetrics, event_level: EventMetrics) -> dict[str, float | int | None]:
    payload = asdict(classification)
    payload.update(asdict(event_level))
    return payload
