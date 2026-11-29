from __future__ import annotations

from benchmark.config import Mode
from metric.auc import AUCMetric
from metric.base import BaseMetric
from metric.ips_scheduling import IPSSchedulingMetric
from metric.logloss import LogLossMetric

__all__ = [
    "AUCMetric",
    "BaseMetric",
    "IPSSchedulingMetric",
    "LogLossMetric",
    "default_metrics",
]


def default_metrics(
    target_drs: tuple[int, ...] | list[int],
    *,
    mode: Mode = "day",
    clip_max: float = 20.0,
    max_interval_days: int = 3650,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[IPSSchedulingMetric, LogLossMetric, AUCMetric]:
    """Return the standard benchmark metric suite with exact static types."""
    return (
        IPSSchedulingMetric(
            target_drs,
            mode=mode,
            clip_max=clip_max,
            max_interval_days=max_interval_days,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed,
        ),
        LogLossMetric(
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed,
        ),
        AUCMetric(
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed,
        ),
    )
