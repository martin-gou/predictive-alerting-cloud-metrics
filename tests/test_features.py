from __future__ import annotations

import numpy as np

from incident_forecasting.features.window_stats import extract_window_feature_tokens, extract_window_features


def test_extract_window_features_shape() -> None:
    window = np.arange(24, dtype=np.float32).reshape(6, 4)
    features = extract_window_features(window)
    assert features.shape == (4 * 7,)


def test_extract_window_feature_tokens_shape() -> None:
    window = np.arange(24, dtype=np.float32).reshape(6, 4)
    tokens = extract_window_feature_tokens(window)
    assert tokens.shape == (7, 4)
