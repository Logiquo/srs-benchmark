from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class BaseMetric[T](Protocol):
    """Unified generic metric interface: each metric owns per-user scoring (T) and aggregation."""

    name: str

    def score_user(
        self,
        *,
        y: np.ndarray,
        delta_t: np.ndarray,
        delta_lapse: np.ndarray,
        p_recall: np.ndarray,
        intervals: dict[int, np.ndarray],
    ) -> T: ...

    def aggregate(self, user_scores: list[T]) -> dict[str, Any]: ...
