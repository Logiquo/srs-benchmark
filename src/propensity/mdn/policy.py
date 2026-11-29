from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import erf as sp_erf
from torch import nn
from torch.nn import functional as F

from benchmark.config import Mode
from benchmark.data import UserData, load_user_data
from propensity.base import PropensityOutput, PropensityRunConfig, PropensitySpec
from propensity.bins import SECONDS_PER_DAY
from propensity.mdn.features import (
    FEATURE_NAMES,
    N_FEATURES,
    extract_features,
    extract_features_at_indices,
)
from propensity.registry import register_propensity

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class _MDNResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class _MDNBackbone(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, n_blocks: int, out_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.ModuleList([_MDNResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h))


def _resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _norm_cdf_np(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + sp_erf(z / _SQRT2))


def _logsumexp_np(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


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


class LogNormalMDNPolicy:
    """Unified ``sec`` + ``day`` propensity model: continuous truncated Log-Normal MDN."""

    name: str = "mdn"
    supported_modes: tuple[Mode, ...] = ("sec", "day")

    def __init__(
        self,
        *,
        n_components: int = 12,
        hidden_dim: int = 256,
        n_blocks: int = 4,
        dropout: float = 0.05,
        device: str = "auto",
        train_user_ids: frozenset[int] | None = None,
        min_days: float = 1.0 / SECONDS_PER_DAY,
        max_days: float = 3650.0,
    ) -> None:
        self.n_components = int(n_components)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.dropout = float(dropout)
        self.min_days = float(min_days)
        self.max_days = float(max_days)
        self.log_min = math.log(self.min_days)
        self.log_max = math.log(self.max_days)
        self.device = _resolve_device(device)
        self.train_user_ids: frozenset[int] = frozenset(train_user_ids or ())
        self.mean = np.zeros(N_FEATURES, dtype=np.float32)
        self.std = np.ones(N_FEATURES, dtype=np.float32)
        self.model = _MDNBackbone(
            in_features=N_FEATURES,
            hidden_dim=self.hidden_dim,
            n_blocks=self.n_blocks,
            out_dim=3 * self.n_components,
            dropout=self.dropout,
        ).to(self.device)
        self.model.eval()
        self.train_metrics: dict[str, Any] = {}

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x.astype(np.float32, copy=False) - self.mean) / self.std, -10.0, 10.0)

    def _unpack_torch(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.n_components
        log_w = F.log_softmax(raw[:, :m], dim=-1)
        mu = torch.clamp(raw[:, m : 2 * m], self.log_min - 1.0, self.log_max + 1.0)
        sigma = torch.exp(torch.clamp(raw[:, 2 * m :], math.log(0.05), math.log(4.0)))
        return log_w, mu, sigma

    def _nll_batch_torch(self, xb: torch.Tensor, log_t: torch.Tensor) -> torch.Tensor:
        log_w, mu, sigma = self._unpack_torch(self.model(xb))
        z = (log_t[:, None] - mu) / sigma
        comp_log_p = log_w - torch.log(sigma) - _LOG_SQRT_2PI - 0.5 * z * z
        log_p_u = torch.logsumexp(comp_log_p, dim=-1)
        w = torch.exp(log_w)
        f_hi = torch.sum(w * 0.5 * (1.0 + torch.erf((self.log_max - mu) / (sigma * _SQRT2))), dim=-1)
        f_lo = torch.sum(w * 0.5 * (1.0 + torch.erf((self.log_min - mu) / (sigma * _SQRT2))), dim=-1)
        log_z = torch.log(torch.clamp(f_hi - f_lo, min=1e-7))
        return -torch.mean(log_p_u - log_t - log_z)

    def fit_users(
        self,
        train_users: Sequence[UserData],
        val_users: Sequence[UserData] = (),
        *,
        max_interval_days: int = 3650,
        epochs: int = 6,
        batch_size: int = 4096,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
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
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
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
        epochs: int = 6,
        batch_size: int = 4096,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> dict[str, Any]:
        if train_user_ids is not None:
            self.train_user_ids = frozenset(int(u) for u in train_user_ids)

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.mean = x_train.mean(axis=0).astype(np.float32)
        self.std = np.maximum(x_train.std(axis=0), 1e-5).astype(np.float32)

        x_tr = torch.from_numpy(self._standardize(x_train))
        dt_tr_clip = np.clip(np.asarray(dt_train, dtype=np.float64), self.min_days, self.max_days)
        log_t_tr = torch.from_numpy(np.log(dt_tr_clip).astype(np.float32))

        has_val = x_val is not None and dt_val is not None and len(dt_val) > 0
        if has_val:
            assert x_val is not None and dt_val is not None
            x_va_std = self._standardize(x_val)
            dt_va = np.clip(np.asarray(dt_val, dtype=np.float64), self.min_days, self.max_days)

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        n_tr = len(log_t_tr)
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            perm = torch.randperm(n_tr)
            tr_loss_sum = 0.0
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_tr[idx].to(self.device, non_blocking=True)
                ltb = log_t_tr[idx].to(self.device, non_blocking=True)
                loss = self._nll_batch_torch(xb, ltb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tr_loss_sum += float(loss.item()) * len(idx)
            sched.step()
            tr_nll = tr_loss_sum / max(n_tr, 1)

            val_sec_nll = float("nan")
            if has_val:
                log_w, mu, sigma = self._predict_params_std(x_va_std, batch_size=batch_size * 2)
                log_pdf, _ = self._sec_pdf_and_cdf(log_w, mu, sigma, dt_va)
                val_sec_nll = float(-np.mean(log_pdf))
                if val_sec_nll < best_val:
                    best_val = val_sec_nll
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

            history.append({"epoch": float(epoch), "train_sec_nll": tr_nll, "val_sec_nll": val_sec_nll})

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.model.eval()

        self.train_metrics = {
            "n_train_rows": int(n_tr),
            "n_val_rows": int(len(dt_val)) if has_val and dt_val is not None else 0,
            "best_val_sec_nll": best_val if has_val else float("nan"),
            "history": history,
        }
        return self.train_metrics

    @torch.no_grad()
    def _predict_params_std(self, x_std: np.ndarray, batch_size: int = 16384) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.model.eval()
        n = len(x_std)
        m = self.n_components
        if n == 0:
            empty = np.empty((0, m), dtype=np.float64)
            return empty, empty, empty
        lw_out = np.empty((n, m), dtype=np.float64)
        mu_out = np.empty((n, m), dtype=np.float64)
        sg_out = np.empty((n, m), dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(x_std[start:end]).to(self.device)
            lw, mu, sg = self._unpack_torch(self.model(xb))
            lw_out[start:end] = lw.cpu().numpy().astype(np.float64)
            mu_out[start:end] = mu.cpu().numpy().astype(np.float64)
            sg_out[start:end] = sg.cpu().numpy().astype(np.float64)
        return lw_out, mu_out, sg_out

    def _raw_cdf_scalar_t(self, w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, log_t: float | np.ndarray) -> np.ndarray:
        lt = np.asarray(log_t, dtype=np.float64)
        z = (float(lt) - mu) / sigma if lt.ndim == 0 else (lt[:, None] - mu) / sigma
        return np.sum(w * _norm_cdf_np(z), axis=1)

    def _sec_pdf_and_cdf(
        self,
        log_w: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        t_days: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        t = np.clip(np.asarray(t_days, dtype=np.float64), self.min_days, self.max_days)
        log_t = np.log(t)
        w = np.exp(log_w)
        z = (log_t[:, None] - mu) / sigma
        comp_log_p = log_w - np.log(sigma) - _LOG_SQRT_2PI - 0.5 * z * z
        log_p_u = _logsumexp_np(comp_log_p, axis=1)

        f_hi = self._raw_cdf_scalar_t(w, mu, sigma, self.log_max)
        f_lo = self._raw_cdf_scalar_t(w, mu, sigma, self.log_min)
        z_norm = np.maximum(f_hi - f_lo, 1e-12)
        log_pdf = log_p_u - log_t - np.log(z_norm)

        f_cur = self._raw_cdf_scalar_t(w, mu, sigma, log_t)
        cdf = np.clip((f_cur - f_lo) / z_norm, 0.0, 1.0)
        return log_pdf, cdf

    def _day_pmf_and_cdf(
        self,
        log_w: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        days: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = np.clip(np.rint(np.asarray(days, dtype=np.float64)), 1.0, self.max_days)
        w = np.exp(log_w)
        f_half = self._raw_cdf_scalar_t(w, mu, sigma, math.log(0.5))
        f_max = self._raw_cdf_scalar_t(w, mu, sigma, self.log_max)
        denom = np.maximum(f_max - f_half, 1e-12)

        f_lo = self._raw_cdf_scalar_t(w, mu, sigma, np.log(d - 0.5))
        f_hi = self._raw_cdf_scalar_t(w, mu, sigma, np.log(np.minimum(d + 0.5, self.max_days)))
        pmf = np.clip(np.maximum(f_hi - f_lo, 1e-15) / denom, 1e-15, 1.0)
        cdf_lo = np.clip((f_lo - f_half) / denom, 0.0, 1.0)
        cdf_hi = np.clip((f_hi - f_half) / denom, 0.0, 1.0)
        return np.log(pmf), cdf_lo, cdf_hi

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

        log_w, mu, sigma = self._predict_params_std(self._standardize(x))
        if mode == "sec":
            log_pi, cdf = self._sec_pdf_and_cdf(log_w, mu, sigma, dt_days)
            return PropensityOutput(review_idx=ridx, log_pi=log_pi, cdf_lo=cdf, cdf_hi=cdf)
        if mode == "day":
            log_pmf, cdf_lo, cdf_hi = self._day_pmf_and_cdf(log_w, mu, sigma, dt_days)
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

        log_w, mu, sigma = self._predict_params_std(self._standardize(x))
        w = np.exp(log_w)
        n = len(x)
        g = len(t_grid_days)
        out = np.empty((n, g), dtype=np.float64)

        if mode == "sec":
            t = np.clip(np.asarray(t_grid_days, dtype=np.float64), self.min_days, self.max_days)
            log_t = np.log(t)
            f_hi = self._raw_cdf_scalar_t(w, mu, sigma, self.log_max)
            f_lo = self._raw_cdf_scalar_t(w, mu, sigma, self.log_min)
            log_z = np.log(np.maximum(f_hi - f_lo, 1e-12))
            for i in range(n):
                z = (log_t[:, None] - mu[i : i + 1, :]) / sigma[i : i + 1, :]
                comp = log_w[i : i + 1, :] - np.log(sigma[i : i + 1, :]) - _LOG_SQRT_2PI - 0.5 * z * z
                out[i] = _logsumexp_np(comp, axis=1) - log_t - log_z[i]
            return out

        if mode == "day":
            d = np.clip(np.rint(np.asarray(t_grid_days, dtype=np.float64)), 1.0, self.max_days)
            lt_lo = np.log(d - 0.5)
            lt_hi = np.log(np.minimum(d + 0.5, self.max_days))
            f_half = self._raw_cdf_scalar_t(w, mu, sigma, math.log(0.5))
            f_max = self._raw_cdf_scalar_t(w, mu, sigma, self.log_max)
            denom = np.maximum(f_max - f_half, 1e-12)
            for i in range(n):
                f_lo_g = np.sum(w[i : i + 1, :] * _norm_cdf_np((lt_lo[:, None] - mu[i : i + 1, :]) / sigma[i : i + 1, :]), axis=1)
                f_hi_g = np.sum(w[i : i + 1, :] * _norm_cdf_np((lt_hi[:, None] - mu[i : i + 1, :]) / sigma[i : i + 1, :]), axis=1)
                pmf = np.clip(np.maximum(f_hi_g - f_lo_g, 1e-15) / denom[i], 1e-15, 1.0)
                out[i] = np.log(pmf)
            return out

        raise ValueError(f"Unsupported mode: {mode!r}")

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "feature_names": list(FEATURE_NAMES),
            "n_components": self.n_components,
            "min_days": self.min_days,
            "max_days": self.max_days,
            "hidden_dim": self.hidden_dim,
            "n_blocks": self.n_blocks,
            "dropout": self.dropout,
            "train_user_ids": sorted(self.train_user_ids),
            "mean": self.mean,
            "std": self.std,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "train_metrics": self.train_metrics,
        }
        torch.save(payload, p)

    @classmethod
    def load(cls, path: Path | str, *, device: str = "auto", **_: Any) -> LogNormalMDNPolicy:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if list(payload.get("feature_names", [])) != list(FEATURE_NAMES):
            raise ValueError("Checkpoint feature_names mismatch with current mdn FEATURE_NAMES")
        obj = cls(
            n_components=int(payload["n_components"]),
            hidden_dim=int(payload["hidden_dim"]),
            n_blocks=int(payload["n_blocks"]),
            dropout=float(payload["dropout"]),
            device=device,
            train_user_ids=frozenset(int(u) for u in payload.get("train_user_ids", [])),
            min_days=float(payload.get("min_days", 1.0 / SECONDS_PER_DAY)),
            max_days=float(payload.get("max_days", 3650.0)),
        )
        obj.mean = np.asarray(payload["mean"], dtype=np.float32)
        obj.std = np.asarray(payload["std"], dtype=np.float32)
        obj.model.load_state_dict({k: v.to(obj.device) for k, v in payload["state_dict"].items()})
        obj.model.eval()
        obj.train_metrics = dict(payload.get("train_metrics", {}))
        return obj


def train_mdn(cfg: PropensityRunConfig, hp: dict[str, Any]) -> tuple[LogNormalMDNPolicy, dict[str, Any]]:
    tr_uids = sorted(set(cfg.train_user_ids))
    va_uids = sorted(set(cfg.val_user_ids))
    val_set = frozenset(va_uids)
    max_per_user = int(hp.get("max_per_user", 20_000))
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

    policy = LogNormalMDNPolicy(
        n_components=int(hp["n_components"]),
        hidden_dim=int(hp["hidden_dim"]),
        n_blocks=int(hp["n_blocks"]),
        dropout=float(hp["dropout"]),
        device=cfg.device,
        max_days=float(cfg.max_interval_days),
    )
    metrics = policy.fit(
        np.concatenate(x_tr, axis=0),
        np.concatenate(dt_tr, axis=0),
        np.concatenate(x_va, axis=0) if x_va else None,
        np.concatenate(dt_va, axis=0) if dt_va else None,
        train_user_ids=frozenset(tr_uids) | val_set,
        epochs=int(hp["epochs"]),
        batch_size=int(hp["batch_size"]),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
        seed=cfg.seed,
    )
    return policy, metrics


register_propensity(
    PropensitySpec(
        name="mdn",
        family="mdn",
        supported_modes=("sec", "day"),
        weights_filename="weights.pt",
        hyperparams={
            "max_per_user": 20_000,
            "n_components": 12,
            "hidden_dim": 256,
            "n_blocks": 4,
            "dropout": 0.05,
            "epochs": 6,
            "batch_size": 4096,
            "lr": 1e-3,
            "weight_decay": 1e-4,
        },
        policy_cls=LogNormalMDNPolicy,
        train_fn=train_mdn,
    )
)
