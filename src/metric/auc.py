from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from metric.base import BaseMetric
from metric.stats import bootstrap_mean_ci


def compute_auc(y: np.ndarray, p_recall: np.ndarray, *, eps: float = 1e-6) -> float:
    """Area Under the ROC Curve (returns NaN when single class or non-finite predictions)."""
    y_int = np.asarray(y, dtype=np.int32)
    p_raw = np.asarray(p_recall, dtype=np.float64)
    if len(np.unique(y_int)) < 2 or not np.isfinite(p_raw).all():
        return float("nan")
    p = np.clip(p_raw, eps, 1.0 - eps)
    return float(roc_auc_score(y_int, p))


class AUCMetric(BaseMetric[float]):
    name = "auc"

    def __init__(self, *, n_resamples: int = 1000, confidence_level: float = 0.95, seed: int = 42) -> None:
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.seed = seed

    def score_user(self, *, y: np.ndarray, p_recall: np.ndarray, **_: Any) -> float:
        return compute_auc(y, p_recall)

    def aggregate(self, user_scores: list[float]) -> dict[str, Any]:
        return bootstrap_mean_ci(
            user_scores,
            n_resamples=self.n_resamples,
            confidence_level=self.confidence_level,
            seed=self.seed,
        ).to_dict()
