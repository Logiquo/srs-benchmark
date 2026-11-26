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
        for dr in target_drs:
            if dr not in self.intervals:
                raise ValueError(f"Missing predicted interval for DR={dr}%")
            if self.intervals[dr].shape != (n,):
                raise ValueError(f"intervals[{dr}] shape {self.intervals[dr].shape} != ({n},)")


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
