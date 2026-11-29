from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from benchmark.config import Mode
from benchmark.data import UserData


@dataclass(frozen=True)
class PropensityOutput:
    """Logging-policy density predictions for a single user.

    Attributes:
        review_idx: Strictly increasing int32 indices into ``user.revlogs``.
        log_pi: ``log pi_hat(Delta_i | H_{i-1})`` evaluated at the observed elapsed
            time ``Delta_i`` (in days for both ``day`` and ``sec`` modes: discrete
            log-PMF for ``day``, continuous log-PDF per day for ``sec``).
        cdf_lo: Optional lower CDF value ``F(Delta_i^-)`` for PIT calibration checks.
        cdf_hi: Optional upper CDF value ``F(Delta_i)`` for PIT calibration checks.
    """

    review_idx: np.ndarray
    log_pi: np.ndarray
    cdf_lo: np.ndarray | None = None
    cdf_hi: np.ndarray | None = None

    def validate(self, mode: Mode = "day") -> None:
        if self.review_idx.ndim != 1 or self.log_pi.ndim != 1:
            raise ValueError("review_idx and log_pi must be 1-D arrays")
        if len(self.review_idx) != len(self.log_pi):
            raise ValueError("review_idx and log_pi must have equal length")
        if len(self.review_idx) > 1 and not bool(np.all(self.review_idx[1:] > self.review_idx[:-1])):
            raise ValueError("review_idx must be strictly increasing")
        if not np.isfinite(self.log_pi).all():
            raise ValueError("log_pi contains NaN or Inf")
        if mode == "day" and len(self.log_pi) > 0 and float(self.log_pi.max()) > 1e-4:
            raise ValueError(f"day mode log_pi must be <= 0 (got max={float(self.log_pi.max()):.6f})")
        for name, arr in (("cdf_lo", self.cdf_lo), ("cdf_hi", self.cdf_hi)):
            if arr is not None:
                if arr.shape != self.log_pi.shape:
                    raise ValueError(f"{name} shape mismatch")
                if not np.isfinite(arr).all():
                    raise ValueError(f"{name} contains NaN or Inf")
        if self.cdf_lo is not None and self.cdf_hi is not None:
            if np.any(self.cdf_lo < -1e-6) or np.any(self.cdf_hi > 1.0 + 1e-6):
                raise ValueError("CDF values must lie in [0, 1]")
            if np.any(self.cdf_lo > self.cdf_hi + 1e-6):
                raise ValueError("cdf_lo must be <= cdf_hi")


class BaseLoggingPolicy(Protocol):
    """Unified pluggable interface for causal logging-policy / propensity estimators.

    A logging policy models ONLY ``pi(Delta_i | H_{i-1})`` — the conditional
    distribution of elapsed review time given strictly past history. It must NEVER
    use current or future recall outcomes ``Y_i``, durations, states, or intervals.
    """

    name: str
    supported_modes: tuple[Mode, ...]
    train_user_ids: frozenset[int]

    def predict_log_density(
        self,
        user: UserData,
        mode: Mode,
        *,
        max_interval_days: int = 3650,
    ) -> PropensityOutput:
        """Return ``log pi_hat(Delta_i | H_{i-1})`` for all valid reviews of ``user``."""
        ...

    def eval_log_density_grid(
        self,
        user: UserData,
        mode: Mode,
        review_indices: np.ndarray,
        t_grid_days: np.ndarray,
        *,
        max_interval_days: int = 3650,
    ) -> np.ndarray:
        """Evaluate ``log pi_hat(t | H_{i-1})`` on an arbitrary time grid ``t_grid_days``."""
        ...

    def save(self, path: Path | str) -> None:
        """Persist trained model weights and metadata (including ``train_user_ids``)."""
        ...

    @classmethod
    def load(cls, path: Path | str, **kwargs: Any) -> BaseLoggingPolicy:
        """Load a persisted logging policy from disk."""
        ...


@dataclass(frozen=True)
class PropensitySpec:
    """Declarative specification for a registered propensity model (mirrors TrainingSpec)."""

    name: str
    family: str
    supported_modes: tuple[Mode, ...]
    weights_filename: str
    hyperparams: dict[str, Any]
    policy_cls: type[Any]
    train_fn: Callable[[PropensityRunConfig, dict[str, Any]], tuple[Any, dict[str, Any]]]
    locked_hyperparams: tuple[str, ...] = ()


@dataclass(frozen=True)
class PropensityRunConfig:
    """Unified, auditable input contract for propensity runs (loaded from TOML)."""

    model_name: str
    processed_dir: Path
    train_user_ids: tuple[int, ...]
    val_user_ids: tuple[int, ...]
    eval_user_ids: tuple[int, ...]
    out_dir: Path
    run_name: str | None = None
    config_path: Path | None = None
    data_dir: Path = Path("data/anki-revlogs-10k-id")
    device: str = "auto"
    num_workers: int = 8
    seed: int = 42
    max_interval_days: int = 3650
    hyperparams: dict[str, Any] = field(default_factory=dict)
