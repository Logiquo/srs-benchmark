from __future__ import annotations

import json
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.config import Mode
from benchmark.data import UserData, load_user_data
from propensity.base import PropensityOutput, PropensityRunConfig, PropensitySpec
from propensity.lgbm.features import (
    FEATURE_NAMES,
    N_FEATURES,
    extract_features,
    extract_features_at_indices,
)
from propensity.registry import register_propensity

SECONDS_PER_DAY = 86400.0


def _import_lgb() -> Any:
    try:
        import lightgbm as lgb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "lightgbm is required for 'lgbm_hist'. Install project dependencies via: uv sync"
        ) from exc
    return lgb


class _QuantileLogBinSpec:
    """Data-adaptive (quantile) log-time partition over ``[min_days, max_days]``.

    Inside each bin ``[e_k, e_{k+1})`` (in days), the density is piecewise-uniform
    in ``log t`` with width ``w_k = log(e_{k+1}) - log(e_k) > 0``:
        ``pi_sec(t) = p_k / (t * w_k)``
    which integrates to ``p_k`` over bin ``k`` and to ``1.0`` globally.
    """

    def __init__(self, log_edges: np.ndarray, *, min_days: float = 1.0 / SECONDS_PER_DAY, max_days: float = 3650.0) -> None:
        edges = np.asarray(log_edges, dtype=np.float64)
        if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0.0):
            raise ValueError("log_edges must be a 1-D strictly increasing array with at least 2 elements")
        self._log_edges = edges
        self._log_widths = np.diff(edges)
        self._log_log_widths = np.log(self._log_widths)
        self.min_days = float(min_days)
        self.max_days = float(max_days)

    @classmethod
    def uniform(cls, n_bins: int = 40, *, min_days: float = 1.0 / SECONDS_PER_DAY, max_days: float = 3650.0) -> _QuantileLogBinSpec:
        return cls(
            np.linspace(math.log(min_days), math.log(max_days), int(n_bins) + 1, dtype=np.float64),
            min_days=min_days,
            max_days=max_days,
        )

    @classmethod
    def from_data(
        cls,
        dt_days: np.ndarray,
        n_bins: int = 40,
        *,
        min_days: float = 1.0 / SECONDS_PER_DAY,
        max_days: float = 3650.0,
        min_log_gap: float = 1e-3,
    ) -> _QuantileLogBinSpec:
        n_bins = int(n_bins)
        log_min = math.log(min_days)
        log_max = math.log(max_days)
        dt = np.asarray(dt_days, dtype=np.float64)
        if len(dt) < 2 * n_bins:
            return cls.uniform(n_bins=n_bins, min_days=min_days, max_days=max_days)

        log_dt = np.log(np.clip(dt, min_days, max_days))
        raw_q = np.quantile(log_dt, np.linspace(0.0, 1.0, n_bins + 1))
        raw_q[0] = log_min
        raw_q[-1] = log_max

        # Deduplicate edges that collapse onto identical discrete timestamps
        kept = [log_min]
        for v in raw_q[1:-1]:
            fv = float(v)
            if fv - kept[-1] >= min_log_gap and log_max - fv >= min_log_gap:
                kept.append(fv)
        kept.append(log_max)

        # If deduplication reduced bin count, iteratively bisect the widest log-interval
        while len(kept) < n_bins + 1:
            widths = [kept[i + 1] - kept[i] for i in range(len(kept) - 1)]
            idx = int(np.argmax(widths))
            mid = 0.5 * (kept[idx] + kept[idx + 1])
            kept.insert(idx + 1, mid)

        return cls(np.asarray(kept, dtype=np.float64), min_days=min_days, max_days=max_days)

    @property
    def num_bins(self) -> int:
        return int(len(self._log_widths))

    @property
    def log_edges(self) -> np.ndarray:
        return self._log_edges

    def days_to_bin(self, t_days: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(t_days, dtype=np.float64), self.min_days, self.max_days)
        lt = np.log(t)
        idx = np.searchsorted(self._log_edges, lt, side="right") - 1
        return np.clip(idx, 0, self.num_bins - 1).astype(np.int64)

    def log_pdf_from_log_probs(self, log_probs: np.ndarray, t_days: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(t_days, dtype=np.float64), self.min_days, self.max_days)
        bins = self.days_to_bin(t)
        row_idx = np.arange(len(t))
        lp = np.asarray(log_probs, dtype=np.float64)[row_idx, bins]
        return lp - np.log(t) - self._log_log_widths[bins]

    def log_pdf_grid_from_log_probs(self, log_probs: np.ndarray, t_grid_days: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(t_grid_days, dtype=np.float64), self.min_days, self.max_days)
        bins = self.days_to_bin(t)
        lp = np.asarray(log_probs, dtype=np.float64)[:, bins]
        return lp - np.log(t)[None, :] - self._log_log_widths[bins][None, :]

    def cdf_from_probs(self, probs: np.ndarray, t_days: np.ndarray | float) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        n = p.shape[0]
        t_arr = np.broadcast_to(np.asarray(t_days, dtype=np.float64), (n,))
        cdf_edges = np.zeros((n, self.num_bins + 1), dtype=np.float64)
        np.cumsum(p, axis=1, out=cdf_edges[:, 1:])
        cdf_edges[:, -1] = 1.0

        out = np.zeros(n, dtype=np.float64)
        hi_mask = t_arr >= self.max_days
        mid_mask = (t_arr > self.min_days) & (~hi_mask)
        out[hi_mask] = 1.0
        if np.any(mid_mask):
            lt = np.log(t_arr[mid_mask])
            k = np.clip(np.searchsorted(self._log_edges, lt, side="right") - 1, 0, self.num_bins - 1)
            frac = np.clip((lt - self._log_edges[k]) / self._log_widths[k], 0.0, 1.0)
            rows = np.flatnonzero(mid_mask)
            out[mid_mask] = cdf_edges[rows, k] + p[rows, k] * frac
        return np.clip(out, 0.0, 1.0)

    def cdf_grid_from_probs(self, probs: np.ndarray, t_grid_days: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        t = np.asarray(t_grid_days, dtype=np.float64)
        n = p.shape[0]
        cdf_edges = np.zeros((n, self.num_bins + 1), dtype=np.float64)
        np.cumsum(p, axis=1, out=cdf_edges[:, 1:])
        cdf_edges[:, -1] = 1.0

        out = np.zeros((n, len(t)), dtype=np.float64)
        hi_mask = t >= self.max_days
        mid_mask = (t > self.min_days) & (~hi_mask)
        out[:, hi_mask] = 1.0
        if np.any(mid_mask):
            lt = np.log(t[mid_mask])
            k = np.clip(np.searchsorted(self._log_edges, lt, side="right") - 1, 0, self.num_bins - 1)
            frac = np.clip((lt - self._log_edges[k]) / self._log_widths[k], 0.0, 1.0)
            out[:, mid_mask] = cdf_edges[:, k] + p[:, k] * frac[None, :]
        return np.clip(out, 0.0, 1.0)

    def day_pmf_and_cdf_from_probs(
        self,
        probs: np.ndarray,
        days: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = np.clip(np.rint(np.asarray(days, dtype=np.float64)), 1.0, self.max_days)
        f_half = self.cdf_from_probs(probs, 0.5)
        denom = np.maximum(1.0 - f_half, 1e-12)
        f_lo = self.cdf_from_probs(probs, d - 0.5)
        f_hi = self.cdf_from_probs(probs, np.minimum(d + 0.5, self.max_days))
        pmf = np.clip(np.maximum(f_hi - f_lo, 1e-15) / denom, 1e-15, 1.0)
        cdf_lo = np.clip((f_lo - f_half) / denom, 0.0, 1.0)
        cdf_hi = np.clip((f_hi - f_half) / denom, 0.0, 1.0)
        return np.log(pmf), cdf_lo, cdf_hi

    def day_log_pmf_grid_from_probs(self, probs: np.ndarray, d_grid: np.ndarray) -> np.ndarray:
        d = np.clip(np.rint(np.asarray(d_grid, dtype=np.float64)), 1.0, self.max_days)
        f_half = self.cdf_from_probs(probs, 0.5)[:, None]
        denom = np.maximum(1.0 - f_half, 1e-12)
        f_lo = self.cdf_grid_from_probs(probs, d - 0.5)
        f_hi = self.cdf_grid_from_probs(probs, np.minimum(d + 0.5, self.max_days))
        pmf = np.clip(np.maximum(f_hi - f_lo, 1e-15) / denom, 1e-15, 1.0)
        return np.log(pmf)


def _extract_user_worker(task: tuple[int, Path, Path, int, int, int]) -> tuple[int, np.ndarray, np.ndarray]:
    uid, data_dir, processed_dir, max_interval_days, max_per_user, seed = task
    user = load_user_data(data_dir, uid, processed_dir=processed_dir)
    _, x, dt = extract_features(user.revlogs, mode="sec", max_interval_days=max_interval_days)
    if len(dt) == 0:
        return uid, np.empty((0, N_FEATURES), dtype=np.float32), np.empty(0, dtype=np.float64)
    if max_per_user > 0 and len(dt) > max_per_user:
        rng = np.random.default_rng(seed + uid)
        sel = np.sort(rng.choice(len(dt), size=max_per_user, replace=False))
        x = x[sel]
        dt = dt[sel]
    return uid, x, dt


class LGBMHistPolicy:
    """Unified ``sec`` + ``day`` propensity model: CPU LightGBM GBDT over quantile log-time bins."""

    name: str = "lgbm_hist"
    supported_modes: tuple[Mode, ...] = ("sec", "day")

    def __init__(
        self,
        *,
        n_bins: int = 40,
        max_days: float = 3650.0,
        log_edges: np.ndarray | list[float] | None = None,
        train_user_ids: frozenset[int] | None = None,
        n_jobs: int = 8,
    ) -> None:
        if log_edges is not None:
            self.bin_spec = _QuantileLogBinSpec(np.asarray(log_edges, dtype=np.float64), max_days=max_days)
        else:
            self.bin_spec = _QuantileLogBinSpec.uniform(n_bins=n_bins, max_days=max_days)
        self.train_user_ids: frozenset[int] = frozenset(train_user_ids or ())
        self.n_jobs = int(n_jobs)
        self.booster: Any = None
        self.train_metrics: dict[str, Any] = {}

    def fit_users(
        self,
        train_users: Sequence[UserData],
        val_users: Sequence[UserData] = (),
        *,
        max_interval_days: int = 3650,
        num_boost_round: int = 250,
        learning_rate: float = 0.12,
        num_leaves: int = 31,
        max_depth: int = 6,
        max_bin: int = 63,
        min_child_samples: int = 100,
        early_stopping_rounds: int = 25,
        seed: int = 42,
    ) -> dict[str, Any]:
        x_tr_list, dt_tr_list = [], []
        for u in train_users:
            _, x, dt = extract_features(u.revlogs, mode="sec", max_interval_days=max_interval_days)
            if len(dt) > 0:
                x_tr_list.append(x)
                dt_tr_list.append(dt)
        x_va_list, dt_va_list = [], []
        for u in val_users:
            _, x, dt = extract_features(u.revlogs, mode="sec", max_interval_days=max_interval_days)
            if len(dt) > 0:
                x_va_list.append(x)
                dt_va_list.append(dt)
        all_uids = frozenset(int(u.user_id) for u in train_users) | frozenset(int(u.user_id) for u in val_users)
        return self.fit(
            np.concatenate(x_tr_list, axis=0),
            np.concatenate(dt_tr_list, axis=0),
            np.concatenate(x_va_list, axis=0) if x_va_list else None,
            np.concatenate(dt_va_list, axis=0) if dt_va_list else None,
            train_user_ids=all_uids,
            num_boost_round=num_boost_round,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            max_bin=max_bin,
            min_child_samples=min_child_samples,
            early_stopping_rounds=early_stopping_rounds,
            seed=seed,
        )

    def fit(
        self,
        x_train: np.ndarray,
        dt_train: np.ndarray,
        x_val: np.ndarray | None = None,
        dt_val: np.ndarray | None = None,
        *,
        train_user_ids: frozenset[int] | set[int] | list[int] | None = None,
        num_boost_round: int = 250,
        learning_rate: float = 0.12,
        num_leaves: int = 31,
        max_depth: int = 6,
        max_bin: int = 63,
        min_child_samples: int = 100,
        early_stopping_rounds: int = 25,
        seed: int = 42,
    ) -> dict[str, Any]:
        lgb = _import_lgb()
        if train_user_ids is not None:
            self.train_user_ids = frozenset(int(u) for u in train_user_ids)

        # Fit quantile bin edges strictly on training elapsed times (zero val/eval leakage)
        self.bin_spec = _QuantileLogBinSpec.from_data(
            dt_train,
            n_bins=self.bin_spec.num_bins,
            max_days=self.bin_spec.max_days,
        )

        y_tr = self.bin_spec.days_to_bin(dt_train).astype(np.int32)
        dtrain = lgb.Dataset(
            x_train.astype(np.float32, copy=False),
            label=y_tr,
            feature_name=list(FEATURE_NAMES),
            params={"max_bin": int(max_bin)},
            free_raw_data=False,
        )

        has_val = x_val is not None and dt_val is not None and len(dt_val) > 0
        valid_sets = [dtrain]
        valid_names = ["train"]
        callbacks: list[Any] = [lgb.log_evaluation(period=50)]
        if has_val:
            assert x_val is not None and dt_val is not None
            y_va = self.bin_spec.days_to_bin(dt_val).astype(np.int32)
            dval = lgb.Dataset(
                x_val.astype(np.float32, copy=False),
                label=y_va,
                reference=dtrain,
                feature_name=list(FEATURE_NAMES),
                free_raw_data=False,
            )
            valid_sets.append(dval)
            valid_names.append("val")
            if early_stopping_rounds > 0:
                callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))

        params = {
            "objective": "multiclass",
            "num_class": self.bin_spec.num_bins,
            "metric": "multi_logloss",
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "max_bin": int(max_bin),
            "min_child_samples": min(min_child_samples, max(1, len(y_tr) // 20)),
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "force_col_wise": True,
            "n_jobs": self.n_jobs,
            "seed": seed,
            "verbose": -1,
        }

        self.booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        val_sec_nll = float("nan")
        if has_val:
            assert x_val is not None and dt_val is not None
            probs_va = self._predict_probs(x_val)
            log_pdf = self.bin_spec.log_pdf_from_log_probs(np.log(probs_va), dt_val)
            val_sec_nll = float(-np.mean(log_pdf))

        self.train_metrics = {
            "n_train_rows": int(len(y_tr)),
            "n_val_rows": int(len(dt_val)) if has_val and dt_val is not None else 0,
            "best_iteration": int(self.booster.best_iteration or num_boost_round),
            "best_val_sec_nll": val_sec_nll,
        }
        return self.train_metrics

    def _predict_probs(self, x: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("LGBMHistPolicy must be fitted or loaded before inference")
        if len(x) == 0:
            return np.empty((0, self.bin_spec.num_bins), dtype=np.float64)
        p = np.asarray(
            self.booster.predict(
                x.astype(np.float32, copy=False),
                num_iteration=self.booster.best_iteration or None,
                num_threads=self.n_jobs,
            ),
            dtype=np.float64,
        )
        if p.ndim == 1:
            p = p.reshape(1, -1)
        p = np.clip(p, 1e-12, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        return p

    def predict_log_density(
        self,
        user: UserData,
        mode: Mode,
        *,
        max_interval_days: int = 3650,
    ) -> PropensityOutput:
        ridx, x, dt_days = extract_features(user.revlogs, mode=mode, max_interval_days=max_interval_days)
        if len(ridx) == 0:
            empty = np.empty(0, dtype=np.float64)
            return PropensityOutput(review_idx=ridx, log_pi=empty, cdf_lo=empty, cdf_hi=empty)

        probs = self._predict_probs(x)
        if mode == "sec":
            log_pi = self.bin_spec.log_pdf_from_log_probs(np.log(probs), dt_days)
            cdf = self.bin_spec.cdf_from_probs(probs, dt_days)
            return PropensityOutput(review_idx=ridx, log_pi=log_pi, cdf_lo=cdf, cdf_hi=cdf)
        if mode == "day":
            log_pmf, cdf_lo, cdf_hi = self.bin_spec.day_pmf_and_cdf_from_probs(probs, dt_days)
            return PropensityOutput(review_idx=ridx, log_pi=log_pmf, cdf_lo=cdf_lo, cdf_hi=cdf_hi)
        raise ValueError(f"Unsupported mode: {mode!r}")

    def eval_log_density_grid(
        self,
        user: UserData,
        mode: Mode,
        review_indices: np.ndarray,
        t_grid_days: np.ndarray,
        *,
        max_interval_days: int = 3650,
    ) -> np.ndarray:
        x = extract_features_at_indices(user.revlogs, review_indices, max_interval_days=max_interval_days)
        if len(x) == 0:
            return np.empty((0, len(t_grid_days)), dtype=np.float64)
        probs = self._predict_probs(x)
        if mode == "sec":
            return self.bin_spec.log_pdf_grid_from_log_probs(np.log(probs), t_grid_days)
        if mode == "day":
            return self.bin_spec.day_log_pmf_grid_from_probs(probs, t_grid_days)
        raise ValueError(f"Unsupported mode: {mode!r}")

    def save(self, path: Path | str) -> None:
        if self.booster is None:
            raise RuntimeError("Cannot save unfitted LGBMHistPolicy")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "feature_names": list(FEATURE_NAMES),
            "n_bins": self.bin_spec.num_bins,
            "max_days": self.bin_spec.max_days,
            "log_edges": self.bin_spec.log_edges.tolist(),
            "train_user_ids": sorted(self.train_user_ids),
            "train_metrics": self.train_metrics,
            "model_str": self.booster.model_to_string(),
        }
        p.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str, *, n_jobs: int = 8, **_: Any) -> LGBMHistPolicy:
        lgb = _import_lgb()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if list(payload.get("feature_names", [])) != list(FEATURE_NAMES):
            raise ValueError("Checkpoint feature_names mismatch with current lgbm FEATURE_NAMES")
        obj = cls(
            n_bins=int(payload["n_bins"]),
            max_days=float(payload.get("max_days", 3650.0)),
            log_edges=payload.get("log_edges"),
            train_user_ids=frozenset(int(u) for u in payload.get("train_user_ids", [])),
            n_jobs=n_jobs,
        )
        obj.booster = lgb.Booster(model_str=payload["model_str"])
        obj.train_metrics = dict(payload.get("train_metrics", {}))
        return obj


def train_lgbm_hist(cfg: PropensityRunConfig, hp: dict[str, Any]) -> tuple[LGBMHistPolicy, dict[str, Any]]:
    tr_uids = sorted(set(cfg.train_user_ids))
    va_uids = sorted(set(cfg.val_user_ids))
    val_set = frozenset(va_uids)
    max_per_user = int(hp.get("max_per_user", 4_000))
    tasks = [(u, cfg.data_dir, cfg.processed_dir, cfg.max_interval_days, max_per_user, cfg.seed) for u in tr_uids + va_uids]
    if cfg.num_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=cfg.num_workers) as pool:
            rows = list(pool.map(_extract_user_worker, tasks, chunksize=max(1, len(tasks) // (cfg.num_workers * 4))))
    else:
        rows = [_extract_user_worker(t) for t in tasks]

    x_tr, dt_tr, x_va, dt_va = [], [], [], []
    for uid, x, dt in rows:
        if len(dt) == 0:
            continue
        if uid in val_set:
            x_va.append(x)
            dt_va.append(dt)
        else:
            x_tr.append(x)
            dt_tr.append(dt)

    policy = LGBMHistPolicy(
        n_bins=int(hp["n_bins"]),
        max_days=float(cfg.max_interval_days),
        n_jobs=cfg.num_workers,
    )
    metrics = policy.fit(
        np.concatenate(x_tr, axis=0),
        np.concatenate(dt_tr, axis=0),
        np.concatenate(x_va, axis=0) if x_va else None,
        np.concatenate(dt_va, axis=0) if dt_va else None,
        train_user_ids=frozenset(tr_uids) | val_set,
        num_boost_round=int(hp["num_boost_round"]),
        learning_rate=float(hp["learning_rate"]),
        num_leaves=int(hp["num_leaves"]),
        max_depth=int(hp.get("max_depth", 6)),
        max_bin=int(hp.get("max_bin", 63)),
        min_child_samples=int(hp["min_child_samples"]),
        early_stopping_rounds=int(hp["early_stopping_rounds"]),
        seed=cfg.seed,
    )
    return policy, metrics


register_propensity(
    PropensitySpec(
        name="lgbm_hist",
        family="lgbm",
        supported_modes=("sec", "day"),
        weights_filename="weights.json",
        hyperparams={
            "max_per_user": 4_000,
            "n_bins": 40,
            "num_boost_round": 250,
            "learning_rate": 0.12,
            "num_leaves": 31,
            "max_depth": 6,
            "max_bin": 63,
            "min_child_samples": 100,
            "early_stopping_rounds": 25,
        },
        policy_cls=LGBMHistPolicy,
        train_fn=train_lgbm_hist,
    )
)
