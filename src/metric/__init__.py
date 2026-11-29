from __future__ import annotations

from metric.auc import AUCMetric
from metric.base import BaseMetric
from metric.ips_scheduling import IPSSchedulingMetric
from metric.logloss import LogLossMetric
from metric.scheduling import SchedulingMetric

__all__ = [
    "AUCMetric",
    "BaseMetric",
    "IPSSchedulingMetric",
    "LogLossMetric",
    "SchedulingMetric",
    "default_metrics",
]


def default_metrics(
    target_drs: tuple[int, ...] | list[int],
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[SchedulingMetric, LogLossMetric, AUCMetric]:
    """Return the standard benchmark metric suite with exact static types."""
    return (
        SchedulingMetric(
            target_drs,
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
