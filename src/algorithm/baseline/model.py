from __future__ import annotations

import math

import numpy as np

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

SECONDS_PER_DAY = 86400.0
MIN_INTERVAL_DAYS = 1.0 / SECONDS_PER_DAY
MAX_INTERVAL_DAYS = 36500.0


def _active(user: UserData, mode: Mode) -> np.ndarray:
    column = "elapsed_seconds" if mode == "sec" else "elapsed_days"
    return user.revlogs[column].to_numpy() > 0


def _binary_intervals(p_recall: np.ndarray, target_drs: list[int]) -> dict[int, np.ndarray]:
    """Emit binary {0, +inf} intervals by thresholding p_recall against each DR."""
    return {
        dr: np.where(p_recall >= dr / 100.0, np.inf, 0.0).astype(np.float64)
        for dr in target_drs
    }


def _output(p_recall: np.ndarray, target_drs: list[int]) -> PredictionOutput:
    return PredictionOutput(
        np.arange(len(p_recall)),
        p_recall,
        _binary_intervals(p_recall, target_drs),
    )


@register_scheduler("avg")
class AvgScheduler:
    name = "avg"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        passed = user.revlogs["rating"].to_numpy() > 1
        active = _active(user, mode)
        prior_count = np.cumsum(active) - active
        prior_pass = np.cumsum(active & passed) - (active & passed)
        p_recall = np.where(prior_count > 0, prior_pass / np.maximum(prior_count, 1), 0.9)
        return _output(p_recall, target_drs)


@register_scheduler("moving_avg")
class MovingAvgScheduler:
    name = "moving_avg"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        passed = user.revlogs["rating"].to_numpy() > 1
        active = _active(user, mode)
        p_recall = np.empty(len(passed), dtype=np.float64)
        logit = 1.2
        for i, (outcome, is_active) in enumerate(zip(passed, active, strict=True)):
            p = 1.0 / (1.0 + math.exp(-logit))
            p_recall[i] = p
            if is_active:
                logit += 0.3 * (int(outcome) - p)
        return _output(p_recall, target_drs)


@register_scheduler("echo")
class EchoScheduler:
    """Adversarial logging-policy echo baseline with asymmetric zero-interval refusal.

    Combines:
    1. Asymmetric zero-interval refusal: uses the strictly causal ``moving_avg`` pass-rate
       estimate; whenever ``p_est < DR``, outputs ``I_i = 0.0`` (guaranteed 0 score, no penalty).
    2. Logging-policy echo: for reviews with ``p_est >= DR``, tracks the historical logging
       policy's interval growth via an EMA of ``log(dt / prev_dt)`` keyed by previous rating
       and emits ``1.5 * pred_dt`` (identical across all DRs), with ``p_recall = NaN`` (no forgetting curve).
    """

    name = "echo"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        revlogs = user.revlogs
        n = len(revlogs)
        card_ids = revlogs["card_id"].to_numpy()
        ratings = revlogs["rating"].to_numpy(dtype=np.int32)
        passed = ratings > 1
        if mode == "sec":
            dt = revlogs["elapsed_seconds"].to_numpy(dtype=np.float64) / SECONDS_PER_DAY
        else:
            dt = revlogs["elapsed_days"].to_numpy(dtype=np.float64)
        active = dt > 0.0

        p_est = np.empty(n, dtype=np.float64)
        pred_dt = np.empty(n, dtype=np.float64)

        logit = 1.2
        alpha = 0.05
        ema_log_ratio: dict[int, float] = {1: -0.7, 2: 0.2, 3: 0.7, 4: 1.0}
        ema_first_log_dt = 0.0
        card_prev_dt: dict[int, float] = {}
        card_prev_rating: dict[int, int] = {}

        for i in range(n):
            p = 1.0 / (1.0 + math.exp(-logit))
            p_est[i] = p

            cid = int(card_ids[i])
            prev_dt = card_prev_dt.get(cid)
            prev_r = card_prev_rating.get(cid)
            if prev_dt is not None and prev_r is not None:
                est_dt = prev_dt * math.exp(ema_log_ratio.get(prev_r, 0.0))
            else:
                est_dt = math.exp(ema_first_log_dt)
            pred_dt[i] = min(max(est_dt, MIN_INTERVAL_DAYS), MAX_INTERVAL_DAYS)

            # Strictly causal state update after predicting review i
            dt_i = float(dt[i])
            if active[i]:
                if prev_dt is not None and prev_r is not None:
                    log_ratio = math.log(dt_i / prev_dt)
                    ema_log_ratio[prev_r] = (1.0 - alpha) * ema_log_ratio.get(prev_r, 0.0) + alpha * log_ratio
                else:
                    ema_first_log_dt = (1.0 - alpha) * ema_first_log_dt + alpha * math.log(dt_i)
                card_prev_dt[cid] = dt_i
                logit += 0.3 * (int(passed[i]) - p)
            card_prev_rating[cid] = int(ratings[i])

        echo_ivl = np.clip(1.5 * pred_dt, MIN_INTERVAL_DAYS, MAX_INTERVAL_DAYS)
        intervals = {
            dr: np.where(p_est >= dr / 100.0, echo_ivl, 0.0).astype(np.float64)
            for dr in target_drs
        }
        return PredictionOutput(
            review_idx=np.arange(n),
            p_recall=np.full(n, np.nan, dtype=np.float64),
            intervals=intervals,
        )
