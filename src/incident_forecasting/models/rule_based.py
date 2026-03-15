from __future__ import annotations

import numpy as np


def score_window(window: np.ndarray) -> float:
    return float(np.max(np.abs(window[-1])))
