from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from benchmark.config import Mode
from benchmark.data import UserData


@dataclass(frozen=True)
class PredictionOutput:
    """Standardized per-user predictions produced by every scheduler."""

    review_idx: np.ndarray
    p_recall: np.ndarray
    intervals: dict[int, np.ndarray]

    def validate(self, target_drs: tuple[int, ...] | list[int]) -> None:
        n = len(self.review_idx)
        if self.p_recall.shape != (n,):
            raise ValueError(f"p_recall shape {self.p_recall.shape} != ({n},)")
        if n > 0 and not (np.isfinite(self.p_recall).all() or np.isnan(self.p_recall).all()):
            raise ValueError("p_recall must be either all finite or all NaN")

        ivl_all_nan: bool | None = None
        for dr in target_drs:
            if dr not in self.intervals:
                raise ValueError(f"Missing predicted interval for DR={dr}%")
            ivl = self.intervals[dr]
            if ivl.shape != (n,):
                raise ValueError(f"intervals[{dr}] shape {ivl.shape} != ({n},)")
            if n > 0:
                is_all_nan = bool(np.isnan(ivl).all())
                is_valid_nonneg = bool(not np.isnan(ivl).any() and (ivl >= 0.0).all())
                if not (is_valid_nonneg or is_all_nan):
                    raise ValueError(f"intervals[{dr}] must be either all non-negative (finite or +inf) or all NaN")
                if ivl_all_nan is None:
                    ivl_all_nan = is_all_nan
                elif ivl_all_nan != is_all_nan:
                    raise ValueError("intervals must be consistently all non-negative or all NaN across all DRs")


class BaseScheduler(Protocol):
    """Unified prequential scheduler contract (no train_mask, no mandatory fit())."""

    name: str
    supported_modes: tuple[Mode, ...]

    def predict_user(
        self,
        user: UserData,
        target_drs: list[int],
        mode: Mode,
    ) -> PredictionOutput: ...
