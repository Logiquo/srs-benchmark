from __future__ import annotations

from math import exp, log

import numpy as np
from scipy.optimize import root_scalar
from scipy.special import betaln, logsumexp

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

type EbisuModel = tuple[float, float, float]

INITIAL_MODEL: EbisuModel = (0.2, 0.2, 512.0)
SECONDS_PER_DAY = 86400
MIN_ELAPSED = 0.001
MIN_INTERVAL, MAX_INTERVAL = 1 / SECONDS_PER_DAY, 36500.0
LOG_HALF = log(0.5)


def predict_recall(model: EbisuModel, elapsed: float) -> float:
    """Return the mean recall probability at the given elapsed time in days."""
    alpha, beta, half_life = model
    return exp(betaln(alpha + elapsed / half_life, beta) - betaln(alpha, beta))


def update_recall(
    model: EbisuModel, success: bool, elapsed: float, *, rebalance: bool = True
) -> EbisuModel:
    """Match the first two moments of the posterior after one Bernoulli review."""
    alpha, beta, half_life = model
    delta = elapsed / half_life

    def log_moment(power: float) -> float:
        shifted = betaln(alpha + delta + power, beta)
        if success:
            return float(shifted)
        # A failure multiplies the prior density by 1 - p**delta.
        return float(logsumexp([betaln(alpha + power, beta), shifted], b=[1, -1]))

    log_normalizer = log_moment(0.0)
    scale = 1.0
    if rebalance:

        def residual(power: float) -> float:
            return log_moment(power) - log_normalizer - LOG_HALF

        upper = 2.0
        while residual(upper) > 0.0:
            upper *= 2.0
        scale = float(root_scalar(residual, bracket=(0.0, upper), xtol=1e-14).root)

    mean = exp(log_moment(scale) - log_normalizer)
    second_moment = exp(log_moment(2 * scale) - log_normalizer)
    variance = second_moment - mean * mean
    concentration = mean * (1 - mean) / variance - 1
    return mean * concentration, (1 - mean) * concentration, half_life * scale


def recall_interval(model: EbisuModel, target: float) -> float:
    """Invert the mean recall curve within the benchmark's interval bounds."""
    alpha, beta, half_life = model
    log_normalizer = betaln(alpha, beta) + log(target)

    def residual(elapsed: float) -> float:
        return float(betaln(alpha + elapsed / half_life, beta) - log_normalizer)

    if residual(MIN_INTERVAL) <= 0.0:
        return MIN_INTERVAL
    if residual(MAX_INTERVAL) >= 0.0:
        return MAX_INTERVAL
    return float(root_scalar(residual, bracket=(MIN_INTERVAL, MAX_INTERVAL)).root)


@register_scheduler("ebisu_v2")
class EbisuV2Scheduler:
    name = "ebisu_v2"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        frame = user.revlogs
        column, scale = (
            ("elapsed_seconds", SECONDS_PER_DAY) if mode == "sec" else ("elapsed_days", 1)
        )
        events = frame[["card_id", column, "rating"]].itertuples(index=False, name=None)
        models: dict[int, EbisuModel] = {}
        review_idx: list[int] = []
        p_recall: list[float] = []
        intervals: dict[int, list[float]] = {dr: [] for dr in target_drs}

        for i, (card_id, delta, rating) in enumerate(events):
            elapsed = max(delta / scale, MIN_ELAPSED)
            model = models.get(card_id)
            if model is None:
                model = INITIAL_MODEL
            else:
                review_idx.append(i)
                p_recall.append(predict_recall(model, elapsed))
                for dr, values in intervals.items():
                    values.append(recall_interval(model, dr / 100))
                if mode == "day" and delta == 0:
                    continue
            models[card_id] = update_recall(model, rating > 1, elapsed)

        return PredictionOutput(
            np.asarray(review_idx, dtype=np.int64),
            np.asarray(p_recall),
            {dr: np.asarray(values) for dr, values in intervals.items()},
        )
