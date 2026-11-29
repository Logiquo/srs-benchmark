from __future__ import annotations

from typing import Any

import numpy as np

from benchmark.config import Mode
from metric.base import BaseMetric
from metric.stats import bootstrap_ratio_ci
from propensity.bins import target_log_uniform_density


def compute_ips_weights(
    delta_t: np.ndarray,
    log_pi: np.ndarray,
    *,
    mode: Mode = "day",
    clip_max: float = 20.0,
    max_interval_days: int = 3650,
) -> np.ndarray:
    """Compute clipped log-uniform importance weights ``min(w(Delta_i) / pi_hat(Delta_i | H_{i-1}), M)``."""
    w_target = target_log_uniform_density(delta_t, mode, max_days=float(max_interval_days))
    pi = np.maximum(np.exp(np.asarray(log_pi, dtype=np.float64)), 1e-12)
    return np.minimum(w_target / pi, float(clip_max))


def compute_ips_scheduling_score(
    delta_t: np.ndarray,
    y: np.ndarray,
    intervals: np.ndarray,
    weights: np.ndarray,
    *,
    dr: int,
    normalize_weights: bool = True,
) -> tuple[float, float, float]:
    """Importance-Weighted Elementary Quantile Score (IPS-EQS, no FLM).

    Because ``weights`` depends strictly on ``(delta_t, H_{i-1})`` and NEVER on ``y``
    or ``intervals``, this scoring rule is strictly proper for the true ``(1 - tau)``
    forgetting-curve quantile even under imperfect propensity estimation or clipping.

    Returns ``(raw_score, oracle_score, ess_ratio)``.
    """
    ivl = np.asarray(intervals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(ivl) == 0 or np.isnan(ivl).any() or not np.isfinite(w).all():
        return float("nan"), float("nan"), float("nan")

    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return float("nan"), float("nan"), 0.0

    w_sq_sum = float(np.dot(w, w))
    ess_ratio = (w_sum * w_sum / w_sq_sum) / len(w) if w_sq_sum > 0.0 else 0.0

    if normalize_weights:
        w_eff = w * (len(w) / w_sum)
    else:
        w_eff = w

    tau = round(1.0 - dr / 100.0, 6)
    claim = delta_t <= ivl
    base = np.where(claim, np.where(y == 1, tau, -(1.0 - tau)), 0.0)
    raw = float(np.mean(w_eff * base))
    oracle = float(np.mean(w_eff * np.where(y == 1, tau, 0.0)))
    return raw, oracle, ess_ratio


class IPSSchedulingMetric(BaseMetric[dict[int, tuple[float, float, float]]]):
    """Strictly proper IPS-weighted Elementary Quantile Score (no FLM)."""

    name = "ips_scheduling"

    def __init__(
        self,
        target_drs: tuple[int, ...] | list[int],
        *,
        mode: Mode = "day",
        clip_max: float = 20.0,
        max_interval_days: int = 3650,
        normalize_weights: bool = True,
        n_resamples: int = 1000,
        confidence_level: float = 0.95,
        seed: int = 42,
    ) -> None:
        self.target_drs = tuple(int(d) for d in target_drs)
        self.mode: Mode = mode
        self.clip_max = float(clip_max)
        self.max_interval_days = int(max_interval_days)
        self.normalize_weights = bool(normalize_weights)
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.seed = seed

    def score_user(
        self,
        *,
        y: np.ndarray,
        delta_t: np.ndarray,
        intervals: dict[int, np.ndarray],
        log_pi: np.ndarray | None = None,
        **_: Any,
    ) -> dict[int, tuple[float, float, float]]:
        if log_pi is None:
            return {dr: (float("nan"), float("nan"), float("nan")) for dr in self.target_drs}
        weights = compute_ips_weights(
            delta_t,
            log_pi,
            mode=self.mode,
            clip_max=self.clip_max,
            max_interval_days=self.max_interval_days,
        )
        return {
            dr: compute_ips_scheduling_score(
                delta_t,
                y,
                intervals[dr],
                weights,
                dr=dr,
                normalize_weights=self.normalize_weights,
            )
            for dr in self.target_drs
        }

    def aggregate(self, user_scores: list[dict[int, tuple[float, float, float]]]) -> dict[str, Any]:
        by_dr: dict[str, Any] = {}
        for dr in self.target_drs:
            raws = [u[dr][0] for u in user_scores if dr in u]
            oracles = [u[dr][1] for u in user_scores if dr in u]
            ess_vals = [u[dr][2] for u in user_scores if dr in u and np.isfinite(u[dr][2])]
            st = bootstrap_ratio_ci(
                raws,
                oracles,
                n_resamples=self.n_resamples,
                confidence_level=self.confidence_level,
                seed=self.seed,
            )
            by_dr[str(dr)] = {
                "skill": st.mean,
                "ci_low": st.ci_low,
                "ci_high": st.ci_high,
                "raw": float(np.mean(raws)) if raws else float("nan"),
                "ess_median": float(np.median(ess_vals)) if ess_vals else float("nan"),
                "ess_mean": float(np.mean(ess_vals)) if ess_vals else float("nan"),
                "n": st.n,
            }
        return by_dr
