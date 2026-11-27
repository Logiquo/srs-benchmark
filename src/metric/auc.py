from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from metric.base import BaseMetric
from metric.stats import bootstrap_mean_ci


@njit(cache=True)
def _auc_sorted_nb(y_sorted: np.ndarray, p_sorted: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U with average-rank tie handling."""
    n = len(p_sorted)
    n_pos = 0
    for i in range(n):
        if y_sorted[i] != 0:
            n_pos += 1
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan

    rank_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        p_i = p_sorted[i]
        while j < n and p_sorted[j] == p_i:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        pos_in_group = 0
        for k in range(i, j):
            if y_sorted[k] != 0:
                pos_in_group += 1
        rank_sum += pos_in_group * avg_rank
        i = j

    return (rank_sum - 0.5 * n_pos * (n_pos + 1)) / (float(n_pos) * float(n_neg))


def compute_auc(y: np.ndarray, p_recall: np.ndarray) -> float:
    """Area Under the ROC Curve (returns NaN when single class or non-finite predictions)."""
    p_raw = np.asarray(p_recall, dtype=np.float64)
    if len(p_raw) == 0 or not np.isfinite(p_raw).all():
        return float("nan")
    y_int = np.asarray(y, dtype=np.int8)
    order = np.argsort(p_raw, kind="quicksort")
    return float(_auc_sorted_nb(y_int[order], p_raw[order]))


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
        y_int = np.asarray(y, dtype=np.int8)
        n_pos = int(np.count_nonzero(y_int))
        if n_pos == 0 or n_pos == len(y_int):
            # Label-undefined (single class) rather than a model NaN; skip uniformly across models.
            return None
        order = np.argsort(p_raw, kind="quicksort")
        return float(_auc_sorted_nb(y_int[order], p_raw[order]))

    def aggregate(self, user_scores: list[float | None]) -> dict[str, Any]:
        defined = [s for s in user_scores if s is not None]
        return bootstrap_mean_ci(
            defined,
            n_resamples=self.n_resamples,
            confidence_level=self.confidence_level,
            seed=self.seed,
        ).to_dict()
