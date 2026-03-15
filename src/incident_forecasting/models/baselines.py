from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional until dependency is installed
    XGBClassifier = None


@dataclass
class BaselineBundle:
    logistic_regression: object
    xgboost: object | None


def train_logistic_regression(
    x_train: np.ndarray,
    y_train: np.ndarray,
    max_iter: int,
    c: float,
    random_state: int,
) -> object:
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter,
                    C=c,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def train_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    scale_pos_weight: float,
    params: dict[str, float | int],
    random_state: int,
) -> object | None:
    if XGBClassifier is None:
        return None

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        scale_pos_weight=scale_pos_weight,
        n_jobs=1,
    )
    model.fit(x_train, y_train)
    return model


def positive_class_weight(labels: np.ndarray) -> float:
    positives = float(labels.sum())
    negatives = float((labels == 0).sum())
    if positives == 0:
        return 1.0
    return max(1.0, negatives / positives)
