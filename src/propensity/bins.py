from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class SecLogBinSpec:
    """Log-spaced continuous time partition over ``[min_days, max_days]`` (in days).

    Default support is ``[1 / 86400, 3650]`` days (1 second to 10 years).
    Inside each bin ``[e_k, e_{k+1})``, density is piecewise-uniform in ``log t``:
        ``pi_sec(t) = p_k / (t * (log e_{k+1} - log e_k))``
    which integrates to ``p_k`` over ``[e_k, e_{k+1})`` and to ``1.0`` globally.

    The continuous CDF ``F_sec(t)`` is piecewise-linear in ``log t`` and projects
    closed-form to integer ``day`` PMFs ``d in {1, ..., max_days}`` via:
        ``pi_day(d) = (F_sec(min(d + 0.5, max_days)) - F_sec(d - 0.5)) / (1 - F_sec(0.5))``
    """

    n_bins: int = 128
    min_days: float = 1.0 / SECONDS_PER_DAY
    max_days: float = 3650.0

    @property
    def num_bins(self) -> int:
        return int(self.n_bins)

    @property
    def log_min(self) -> float:
        return math.log(self.min_days)

    @property
    def log_max(self) -> float:
        return math.log(self.max_days)

    @property
    def delta_log(self) -> float:
        return (self.log_max - self.log_min) / self.n_bins

    def log_edges(self) -> np.ndarray:
        return np.linspace(self.log_min, self.log_max, self.n_bins + 1, dtype=np.float64)

    def edges(self) -> np.ndarray:
        return np.exp(self.log_edges())

    def days_to_bin(self, t_days: np.ndarray) -> np.ndarray:
        """Map positive elapsed times (in days) to bin indices in ``[0, n_bins - 1]``."""
        t = np.clip(np.asarray(t_days, dtype=np.float64), self.min_days, self.max_days)
        pos = np.floor((np.log(t) - self.log_min) / self.delta_log).astype(np.int64)
        return np.clip(pos, 0, self.n_bins - 1)

    def log_pdf_from_log_probs(self, log_probs: np.ndarray, t_days: np.ndarray) -> np.ndarray:
        """Evaluate ``log pi_sec(t_days)`` (per day) for paired rows ``(N, K)`` and ``(N,)``."""
        t = np.clip(np.asarray(t_days, dtype=np.float64), self.min_days, self.max_days)
        bins = self.days_to_bin(t)
        row_idx = np.arange(len(t))
        lp = np.asarray(log_probs, dtype=np.float64)[row_idx, bins]
        return lp - np.log(t) - math.log(self.delta_log)

    def log_pdf_grid_from_log_probs(self, log_probs: np.ndarray, t_grid_days: np.ndarray) -> np.ndarray:
        """Evaluate ``log pi_sec(t)`` for ``(N, K)`` log-probs on grid ``(G,)`` -> ``(N, G)``."""
        t = np.clip(np.asarray(t_grid_days, dtype=np.float64), self.min_days, self.max_days)
        bins = self.days_to_bin(t)
        lp = np.asarray(log_probs, dtype=np.float64)[:, bins]
        return lp - np.log(t)[None, :] - math.log(self.delta_log)

    def cdf_from_probs(self, probs: np.ndarray, t_days: np.ndarray) -> np.ndarray:
        """Evaluate continuous CDF ``F_sec(t_days)`` for paired rows ``(N, K)`` and ``(N,)``.

        Also supports ``t_days`` as a scalar float or 1-D broadcastable array.
        """
        p = np.asarray(probs, dtype=np.float64)
        n = p.shape[0]
        t_arr = np.broadcast_to(np.asarray(t_days, dtype=np.float64), (n,))
        cdf_edges = np.zeros((n, self.n_bins + 1), dtype=np.float64)
        np.cumsum(p, axis=1, out=cdf_edges[:, 1:])
        cdf_edges[:, -1] = 1.0

        out = np.zeros(n, dtype=np.float64)
        hi_mask = t_arr >= self.max_days
        mid_mask = (t_arr > self.min_days) & (~hi_mask)
        out[hi_mask] = 1.0
        if np.any(mid_mask):
            u = (np.log(t_arr[mid_mask]) - self.log_min) / self.delta_log
            k = np.clip(np.floor(u).astype(np.int64), 0, self.n_bins - 1)
            frac = np.clip(u - k, 0.0, 1.0)
            rows = np.flatnonzero(mid_mask)
            out[mid_mask] = cdf_edges[rows, k] + p[rows, k] * frac
        return np.clip(out, 0.0, 1.0)

    def cdf_grid_from_probs(self, probs: np.ndarray, t_grid_days: np.ndarray) -> np.ndarray:
        """Evaluate ``F_sec(t)`` for ``(N, K)`` probs on grid ``(G,)`` -> ``(N, G)``."""
        p = np.asarray(probs, dtype=np.float64)
        t = np.asarray(t_grid_days, dtype=np.float64)
        n = p.shape[0]
        g = len(t)
        cdf_edges = np.zeros((n, self.n_bins + 1), dtype=np.float64)
        np.cumsum(p, axis=1, out=cdf_edges[:, 1:])
        cdf_edges[:, -1] = 1.0

        out = np.zeros((n, g), dtype=np.float64)
        hi_mask = t >= self.max_days
        mid_mask = (t > self.min_days) & (~hi_mask)
        out[:, hi_mask] = 1.0
        if np.any(mid_mask):
            u = (np.log(t[mid_mask]) - self.log_min) / self.delta_log
            k = np.clip(np.floor(u).astype(np.int64), 0, self.n_bins - 1)
            frac = np.clip(u - k, 0.0, 1.0)
            out[:, mid_mask] = cdf_edges[:, k] + p[:, k] * frac[None, :]
        return np.clip(out, 0.0, 1.0)

    def day_pmf_and_cdf_from_probs(
        self,
        probs: np.ndarray,
        days: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ``(N, K)`` continuous bin probs to integer ``day`` PMF and CDFs.

        Returns ``(log_pmf, cdf_lo, cdf_hi)`` for paired rows ``(N,)``.
        """
        d = np.clip(np.rint(np.asarray(days, dtype=np.float64)), 1.0, self.max_days)
        t_lo = d - 0.5
        t_hi = np.minimum(d + 0.5, self.max_days)

        f_half = self.cdf_from_probs(probs, np.full(len(d), 0.5, dtype=np.float64))
        denom = np.maximum(1.0 - f_half, 1e-12)
        f_lo = self.cdf_from_probs(probs, t_lo)
        f_hi = self.cdf_from_probs(probs, t_hi)

        pmf = np.maximum(f_hi - f_lo, 1e-15) / denom
        pmf = np.clip(pmf, 1e-15, 1.0)
        cdf_lo = np.clip((f_lo - f_half) / denom, 0.0, 1.0)
        cdf_hi = np.clip((f_hi - f_half) / denom, 0.0, 1.0)
        return np.log(pmf), cdf_lo, cdf_hi

    def day_log_pmf_grid_from_probs(self, probs: np.ndarray, day_grid: np.ndarray) -> np.ndarray:
        """Project ``(N, K)`` probs to integer ``day`` log-PMF on ``day_grid`` -> ``(N, G)``."""
        d = np.clip(np.rint(np.asarray(day_grid, dtype=np.float64)), 1.0, self.max_days)
        t_lo = d - 0.5
        t_hi = np.minimum(d + 0.5, self.max_days)

        f_half = self.cdf_from_probs(probs, np.full(probs.shape[0], 0.5, dtype=np.float64))
        denom = np.maximum(1.0 - f_half, 1e-12)[:, None]
        f_lo = self.cdf_grid_from_probs(probs, t_lo)
        f_hi = self.cdf_grid_from_probs(probs, t_hi)
        pmf = np.clip(np.maximum(f_hi - f_lo, 1e-15) / denom, 1e-15, 1.0)
        return np.log(pmf)

    def target_w_sec(self, t_days: np.ndarray) -> np.ndarray:
        """Continuous normalized log-uniform target density ``w_sec(t) = 1 / (t * log(t_max/t_min))``."""
        t = np.clip(np.asarray(t_days, dtype=np.float64), self.min_days, self.max_days)
        return 1.0 / (t * (self.log_max - self.log_min))

    def target_w_day(self, days: np.ndarray) -> np.ndarray:
        """Discrete normalized log-uniform target PMF ``w_day(d) = (1/d) / H_{max_day}``."""
        max_d = int(round(self.max_days))
        d = np.clip(np.asarray(days, dtype=np.float64), 1.0, float(max_d))
        h_n = float(np.sum(1.0 / np.arange(1, max_d + 1, dtype=np.float64)))
        return (1.0 / d) / h_n


def target_log_uniform_density(
    delta_t_days: np.ndarray,
    mode: str,
    *,
    min_days: float = 1.0 / SECONDS_PER_DAY,
    max_days: float = 3650.0,
) -> np.ndarray:
    """Normalized log-uniform target density/PMF ``w(Delta)`` for IPS-EQS."""
    t = np.asarray(delta_t_days, dtype=np.float64)
    if mode == "day":
        max_d = int(round(max_days))
        d = np.clip(t, 1.0, float(max_d))
        h_n = float(np.sum(1.0 / np.arange(1, max_d + 1, dtype=np.float64)))
        return (1.0 / d) / h_n
    if mode == "sec":
        tc = np.clip(t, min_days, max_days)
        return 1.0 / (tc * math.log(max_days / min_days))
    raise ValueError(f"Unsupported mode: {mode!r}")


@dataclass(frozen=True)
class DayBinSpec:
    """Legacy hybrid exact-integer + log-spaced integer bin partition of [1, max_day]."""

    starts: np.ndarray  # inclusive integer start of each bin, shape (K,)
    ends: np.ndarray    # inclusive integer end of each bin, shape (K,)
    widths: np.ndarray  # ends - starts + 1, shape (K,)
    max_day: int

    @property
    def num_bins(self) -> int:
        return int(len(self.starts))

    @classmethod
    def default(cls, exact_upto: int = 60, n_tail_bins: int = 68, max_day: int = 3650) -> DayBinSpec:
        exact_starts = np.arange(1, exact_upto + 1, dtype=np.int32)
        exact_ends = exact_starts.copy()

        raw_edges = np.geomspace(exact_upto + 1, max_day + 1, n_tail_bins + 1)
        edges = [exact_upto + 1]
        for val in raw_edges[1:-1]:
            nxt = max(edges[-1] + 1, int(round(float(val))))
            if nxt <= max_day:
                edges.append(nxt)
        edges.append(max_day + 1)

        tail_starts = np.array(edges[:-1], dtype=np.int32)
        tail_ends = np.array(edges[1:], dtype=np.int32) - 1

        starts = np.concatenate([exact_starts, tail_starts])
        ends = np.concatenate([exact_ends, tail_ends])
        widths = (ends - starts + 1).astype(np.int32)
        assert int(starts[0]) == 1 and int(ends[-1]) == max_day
        assert np.all(starts[1:] == ends[:-1] + 1)
        assert np.all(widths >= 1)
        return cls(starts=starts, ends=ends, widths=widths, max_day=max_day)

    def day_to_bin(self, days: np.ndarray) -> np.ndarray:
        d = np.clip(np.asarray(days, dtype=np.int32), 1, self.max_day)
        idx = np.searchsorted(self.ends, d, side="left")
        return idx.astype(np.int64)

    def log_widths(self) -> np.ndarray:
        return np.log(self.widths.astype(np.float64))

    def log_uniform_target_pmf(self) -> np.ndarray:
        d = np.arange(1, self.max_day + 1, dtype=np.float64)
        inv = 1.0 / d
        return inv / inv.sum()

    def target_w_for_days(self, days: np.ndarray) -> np.ndarray:
        d = np.clip(np.asarray(days, dtype=np.float64), 1.0, float(self.max_day))
        h_n = float(np.sum(1.0 / np.arange(1, self.max_day + 1, dtype=np.float64)))
        return (1.0 / d) / h_n
