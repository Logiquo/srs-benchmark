from __future__ import annotations

import math

import numpy as np

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData


def _output(p_recall: np.ndarray, target_drs: list[int]) -> PredictionOutput:
    return PredictionOutput(
        np.arange(len(p_recall)),
        p_recall,
        {dr: np.full_like(p_recall, np.nan) for dr in target_drs},
    )


@register_scheduler("avg")
class AvgScheduler:
    name = "avg"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        passed = user.revlogs["rating"].to_numpy() > 1
        p_recall = np.full(len(passed), 0.9)
        p_recall[1:] = np.cumsum(passed[:-1]) / np.arange(1, len(passed))
        return _output(p_recall, target_drs)


@register_scheduler("moving_avg")
class MovingAvgScheduler:
    name = "moving_avg"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        passed = user.revlogs["rating"].to_numpy() > 1
        p_recall = np.empty(len(passed))
        logit = 1.2
        for i, outcome in enumerate(passed):
            p = 1 / (1 + math.exp(-logit))
            p_recall[i] = p
            logit += 0.3 * (int(outcome) - p)
        return _output(p_recall, target_drs)
