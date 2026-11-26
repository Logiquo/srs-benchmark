from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from metric.base import BaseMetric
from metric.stats import bootstrap_mean_ci


def compute_auc(y: np.ndarray, p_recall: np.ndarray) -> float:
    """Area Under the ROC Curve (returns NaN when single class or non-finite predictions)."""
    y_int = np.asarray(y, dtype=np.int32)
    p_raw = np.asarray(p_recall, dtype=np.float64)
    if len(p_raw) == 0 or not np.isfinite(p_raw).all() or len(np.unique(y_int)) < 2:
        return float("nan")
    return float(roc_auc_score(y_int, p_raw))


class AUCMetric(BaseMetric[float | None]):
    name = "auc"

    def __init__(self, *, n_resamples: int = 1000, confidence_level: float = 0.95, seed: int = 42) -> None:
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.seed = seed

    def score_user(self, *, y: np.ndarray, p_recall: np.ndarray, **_: Any) -> float | None:
        p_raw = np.asarray(p_recall, dtype=np.float64)
        if len(p_raw) == 0 or not np.isfinite(p_raw).all():
            return float("nan")
        y_int = np.asarray(y, dtype=np.int32)
        if len(np.unique(y_int)) < 2:
            # Label-undefined (single class) rather than a model NaN; skip uniformly across models.
            return None
        return float(roc_auc_score(y_int, p_raw))

    def aggregate(self, user_scores: list[float | None]) -> dict[str, Any]:
        defined = [s for s in user_scores if s is not None]
        return bootstrap_mean_ci(
            defined,
            n_resamples=self.n_resamples,
            confidence_level=self.confidence_level,
            seed=self.seed,
        ).to_dict()
