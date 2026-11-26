from __future__ import annotations

import math
from typing import Callable

import numpy as np


def invert_monotonic_curve(
    curve_fn: Callable[[np.ndarray], np.ndarray],
    target_r: float,
    n_samples: int,
    *,
    lo: float = 1e-4,
    hi: float = 36500.0,
    iters: int = 30,
) -> np.ndarray:
    """Vectorized bisection in log-time to invert a strictly decreasing forgetting curve R(t) = target_r."""
    log_lo = np.full(n_samples, math.log(lo), dtype=np.float64)
    log_hi = np.full(n_samples, math.log(hi), dtype=np.float64)
    for _ in range(iters):
        mid = 0.5 * (log_lo + log_hi)
        r_mid = curve_fn(np.exp(mid))
        go_right = r_mid > target_r
        log_lo = np.where(go_right, mid, log_lo)
        log_hi = np.where(go_right, log_hi, mid)
    return np.exp(0.5 * (log_lo + log_hi))
