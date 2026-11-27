from __future__ import annotations

from typing import Any

import numpy as np

from metric.base import BaseMetric
from metric.stats import bootstrap_mean_ci

_EPS = float(np.finfo(np.float64).eps)


def compute_logloss(y: np.ndarray, p_recall: np.ndarray) -> float:
    """Binary cross-entropy (Log Loss; returns NaN if predictions contain NaN/Inf)."""
    p_raw = np.asarray(p_recall, dtype=np.float64)
    if len(p_raw) == 0 or not np.isfinite(p_raw).all():
        return float("nan")
    p = np.clip(p_raw, _EPS, 1.0 - _EPS)
    y_f = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))


class LogLossMetric(BaseMetric[float]):
    name = "log_loss"

    def __init__(self, *, n_resamples: int = 1000, confidence_level: float = 0.95, seed: int = 42) -> None:
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.seed = seed

    def score_user(self, *, y: np.ndarray, p_recall: np.ndarray, **_: Any) -> float:
        return compute_logloss(y, p_recall)

    def aggregate(self, user_scores: list[float]) -> dict[str, Any]:
        return bootstrap_mean_ci(
            user_scores,
            n_resamples=self.n_resamples,
            confidence_level=self.confidence_level,
            seed=self.seed,
        ).to_dict()
