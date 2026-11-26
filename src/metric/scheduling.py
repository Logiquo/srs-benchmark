from __future__ import annotations

from typing import Any

import numpy as np

from metric.base import BaseMetric
from metric.stats import bootstrap_ratio_ci


def compute_scheduling_score(
    delta_t: np.ndarray,
    y: np.ndarray,
    delta_lapse: np.ndarray,
    intervals: np.ndarray,
    *,
    dr: int,
) -> tuple[float, float]:
    """Future-Lapse Monotonicity Upper Bound Elementary Quantile Score.

    Returns ``(raw_score, oracle_score)``.
    """
    ivl = np.asarray(intervals, dtype=np.float64)
    if len(ivl) == 0 or not np.isfinite(ivl).all():
        return float("nan"), float("nan")
    tau = round(1.0 - dr / 100.0, 6)
    claim = delta_t <= ivl
    busted = claim & (ivl >= delta_lapse)
    safe_win = claim & (~busted) & (y == 1)

    s = np.where(busted, -(1.0 - tau), np.where(safe_win, tau, 0.0))
    oracle = float(np.mean(np.where(y == 1, tau, 0.0)))
    return float(np.mean(s)), oracle


def compute_scheduling_skill(
    delta_t: np.ndarray,
    y: np.ndarray,
    delta_lapse: np.ndarray,
    intervals: np.ndarray,
    *,
    dr: int,
) -> float:
    """Single-number Scheduling Skill Score (higher is better; 1.0 = Oracle)."""
    raw, oracle = compute_scheduling_score(delta_t, y, delta_lapse, intervals, dr=dr)
    return raw / oracle if oracle > 0.0 else float("nan")


class SchedulingMetric(BaseMetric[dict[int, tuple[float, float]]]):
    name = "scheduling"

    def __init__(
        self,
        target_drs: tuple[int, ...] | list[int],
        *,
        n_resamples: int = 1000,
        confidence_level: float = 0.95,
        seed: int = 42,
    ) -> None:
        self.target_drs = tuple(int(d) for d in target_drs)
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.seed = seed

    def score_user(
        self,
        *,
        y: np.ndarray,
        delta_t: np.ndarray,
        delta_lapse: np.ndarray,
        intervals: dict[int, np.ndarray],
        **_: Any,
    ) -> dict[int, tuple[float, float]]:
        return {
            dr: compute_scheduling_score(delta_t, y, delta_lapse, intervals[dr], dr=dr)
            for dr in self.target_drs
        }

    def aggregate(self, user_scores: list[dict[int, tuple[float, float]]]) -> dict[str, Any]:
        by_dr: dict[str, Any] = {}
        skills: list[float] = []
        for dr in self.target_drs:
            raws = [u[dr][0] for u in user_scores if dr in u]
            oracles = [u[dr][1] for u in user_scores if dr in u]
            st = bootstrap_ratio_ci(
                raws,
                oracles,
                n_resamples=self.n_resamples,
                confidence_level=self.confidence_level,
                seed=self.seed,
            )
            if np.isfinite(st.mean):
                skills.append(st.mean)
            by_dr[str(dr)] = {
                "skill": st.mean,
                "ci_low": st.ci_low,
                "ci_high": st.ci_high,
                "raw": float(np.mean(raws)) if raws else float("nan"),
                "n": st.n,
            }
        return {
            "mean_skill": float(np.mean(skills)) if skills else float("nan"),
            "by_dr": by_dr,
        }
