from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SummaryStat:
    mean: float
    ci_low: float
    ci_high: float
    n: int

    def to_dict(self) -> dict[str, float | int]:
        return {"mean": self.mean, "ci_low": self.ci_low, "ci_high": self.ci_high, "n": self.n}


def bootstrap_mean_ci(
    values: np.ndarray | list[float],
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    strict_nan: bool = True,
) -> SummaryStat:
    """User-level mean and percentile bootstrap confidence interval."""
    raw = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(raw)
    if strict_nan and len(raw) > 0 and not finite_mask.all():
        return SummaryStat(float("nan"), float("nan"), float("nan"), int(finite_mask.sum()))
    arr = raw[finite_mask]
    n = len(arr)
    if n == 0:
        return SummaryStat(float("nan"), float("nan"), float("nan"), 0)
    mean = float(np.mean(arr))
    if n == 1 or n_resamples <= 0:
        return SummaryStat(mean, mean, mean, n)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = np.mean(arr[idx], axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return SummaryStat(mean, float(lo), float(hi), n)


def bootstrap_ratio_ci(
    numerators: np.ndarray | list[float],
    denominators: np.ndarray | list[float],
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    strict_nan: bool = True,
) -> SummaryStat:
    """User-level ratio-of-means (mean(num) / mean(den)) and percentile bootstrap CI."""
    num_raw = np.asarray(numerators, dtype=np.float64)
    den_raw = np.asarray(denominators, dtype=np.float64)
    valid = np.isfinite(num_raw) & np.isfinite(den_raw)
    if strict_nan and len(num_raw) > 0 and not valid.all():
        return SummaryStat(float("nan"), float("nan"), float("nan"), int(valid.sum()))
    num, den = num_raw[valid], den_raw[valid]
    n = len(num)
    if n == 0 or float(np.mean(den)) <= 0.0:
        return SummaryStat(float("nan"), float("nan"), float("nan"), n)
    ratio = float(np.mean(num) / np.mean(den))
    if n == 1 or n_resamples <= 0:
        return SummaryStat(ratio, ratio, ratio, n)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_den = np.mean(den[idx], axis=1)
    boot_num = np.mean(num[idx], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.where(boot_den > 0.0, boot_num / boot_den, np.nan)
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0:
        return SummaryStat(ratio, ratio, ratio, n)
    alpha = (1.0 - confidence_level) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return SummaryStat(ratio, float(lo), float(hi), n)
