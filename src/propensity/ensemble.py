from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from benchmark.config import Mode
from propensity.base import PropensityOutput


def _propensity_run_dir(out_dir: Path, run_name: str) -> Path:
    return out_dir / "runs" / run_name


def _propensity_cache_dir(out_dir: Path, mode: Mode, split: str, run_name: str) -> Path:
    return out_dir / mode / split / run_name


def fit_stacking_weights(
    log_pi_matrix: np.ndarray,
    *,
    min_weight: float = 0.0,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Fit validation-NLL optimal linear mixture weights on the simplex.

    Solves the convex optimization problem::

        min_{alpha in Delta_eps^{K-1}} -(1 / N) * sum_j log(sum_m alpha_m * exp(log_pi[m, j]))

    using the exact reparameterization ``alpha_m = eps + (1 - K * eps) * theta_m``
    with ``theta in Delta^{K-1}`` and parameter-free EM fixed-point updates, which
    monotonically decrease NLL and converge globally to the KKT optimum.

    Args:
        log_pi_matrix: Array of shape ``(K, N)`` containing log-densities (or log-PMFs)
            of ``K`` propensity models on ``N`` validation reviews.
        min_weight: Optional defensive lower bound ``eps in [0, 1 / K]`` on every weight.
        max_iter: Maximum number of EM iterations.
        tol: L-infinity convergence tolerance on ``alpha``.

    Returns:
        ``(alpha, ensemble_nll)`` where ``alpha`` has shape ``(K,)``, sums to 1, and
        satisfies ``alpha >= min_weight``.
    """
    lp = np.asarray(log_pi_matrix, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError(f"log_pi_matrix must be 2-D (K, N), got shape {lp.shape}")
    k, n = lp.shape
    if k < 1 or n < 1:
        raise ValueError(f"log_pi_matrix must be non-empty, got shape {lp.shape}")
    if not np.isfinite(lp).all():
        raise ValueError("log_pi_matrix contains NaN or Inf")
    eps = float(min_weight)
    if eps < 0.0 or eps > 1.0 / k + 1e-12:
        raise ValueError(f"min_weight must lie in [0, 1/{k}], got {min_weight}")
    eps = min(eps, 1.0 / k)

    # Shift each review by max_m log_pi[m, j] for exact float64 stability.
    col_max = np.max(lp, axis=0, keepdims=True)
    p = np.exp(lp - col_max)  # (K, N), entries in (0, 1]

    if k == 1 or abs(1.0 - k * eps) < 1e-15:
        alpha = np.full(k, 1.0 / k, dtype=np.float64)
        mix = alpha @ p
        nll = float(-np.mean(col_max[0] + np.log(np.maximum(mix, 1e-300))))
        return alpha, nll

    rem = 1.0 - k * eps
    p_tilde = eps * np.sum(p, axis=0, keepdims=True) + rem * p  # (K, N)

    theta = np.full(k, 1.0 / k, dtype=np.float64)
    for _ in range(max_iter):
        denom = np.maximum(theta @ p_tilde, 1e-300)  # (N,)
        # EM update: theta_m <- theta_m * mean_j(p_tilde[m, j] / denom[j])
        grad_ratio = (p_tilde @ (1.0 / denom)) / float(n)
        theta_new = theta * grad_ratio
        s = float(theta_new.sum())
        if s > 0.0:
            theta_new /= s
        else:
            theta_new = np.full(k, 1.0 / k, dtype=np.float64)
        if float(np.max(np.abs(theta_new - theta))) <= tol:
            theta = theta_new
            break
        theta = theta_new

    alpha = eps + rem * theta
    alpha = np.maximum(alpha, eps)
    alpha /= float(alpha.sum())
    mix = alpha @ p
    nll = float(-np.mean(col_max[0] + np.log(np.maximum(mix, 1e-300))))
    return alpha, nll


def combine_propensity_arrays(
    log_pi_list: Sequence[np.ndarray],
    weights: np.ndarray | Sequence[float],
    *,
    cdf_lo_list: Sequence[np.ndarray | None] | None = None,
    cdf_hi_list: Sequence[np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute linear-mixture ``log_pi``, ``cdf_lo``, and ``cdf_hi`` in log-space."""
    alpha = np.asarray(weights, dtype=np.float64)
    k = len(log_pi_list)
    if k == 0 or alpha.shape != (k,):
        raise ValueError(f"Expected {k} weights, got shape {alpha.shape}")
    if np.any(alpha < -1e-12) or not np.isclose(float(alpha.sum()), 1.0, atol=1e-6):
        raise ValueError(f"Weights must be non-negative and sum to 1, got {alpha}")

    active = np.flatnonzero(alpha > 0.0)
    if len(active) == 0:
        raise ValueError("At least one ensemble weight must be strictly positive")

    stacked = np.stack([np.asarray(log_pi_list[m], dtype=np.float64) for m in active], axis=0)
    log_alpha = np.log(alpha[active])[:, None]
    shifted = log_alpha + stacked
    m_max = np.max(shifted, axis=0, keepdims=True)
    log_pi_ens = (m_max[0] + np.log(np.sum(np.exp(shifted - m_max), axis=0))).astype(np.float64)

    cdf_lo_ens: np.ndarray | None = None
    cdf_hi_ens: np.ndarray | None = None
    if (
        cdf_lo_list is not None
        and cdf_hi_list is not None
        and all(cdf_lo_list[m] is not None and cdf_hi_list[m] is not None for m in active)
    ):
        lo_stack = np.stack([np.asarray(cdf_lo_list[m], dtype=np.float64) for m in active], axis=0)
        hi_stack = np.stack([np.asarray(cdf_hi_list[m], dtype=np.float64) for m in active], axis=0)
        w_act = alpha[active]
        cdf_lo_ens = np.clip(np.tensordot(w_act, lo_stack, axes=1), 0.0, 1.0)
        cdf_hi_ens = np.clip(np.tensordot(w_act, hi_stack, axes=1), 0.0, 1.0)
        cdf_hi_ens = np.maximum(cdf_hi_ens, cdf_lo_ens)

    return log_pi_ens, cdf_lo_ens, cdf_hi_ens


def combine_propensity_outputs(
    outputs: Sequence[PropensityOutput],
    weights: np.ndarray | Sequence[float],
    *,
    mode: Mode = "day",
) -> PropensityOutput:
    """Combine aligned per-user ``PropensityOutput`` objects into an ensemble output."""
    if not outputs:
        raise ValueError("outputs must be non-empty")
    ref_idx = outputs[0].review_idx
    for k, out in enumerate(outputs[1:], start=1):
        if not np.array_equal(ref_idx, out.review_idx):
            raise ValueError(f"review_idx mismatch between member 0 and member {k}")
    log_pi, cdf_lo, cdf_hi = combine_propensity_arrays(
        [o.log_pi for o in outputs],
        weights,
        cdf_lo_list=[o.cdf_lo for o in outputs],
        cdf_hi_list=[o.cdf_hi for o in outputs],
    )
    ens = PropensityOutput(
        review_idx=ref_idx.astype(np.int32, copy=False),
        log_pi=log_pi,
        cdf_lo=cdf_lo,
        cdf_hi=cdf_hi,
    )
    ens.validate(mode)
    return ens


def _read_propensity_parquet(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    table = pq.read_table(path)
    ridx = table.column("review_idx").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    lp = table.column("log_pi").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    lo = (
        table.column("cdf_lo").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        if "cdf_lo" in table.column_names
        else None
    )
    hi = (
        table.column("cdf_hi").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        if "cdf_hi" in table.column_names
        else None
    )
    return ridx, lp, lo, hi


def _write_propensity_parquet(out_dir: Path, uid: int, pred: PropensityOutput) -> None:
    cols: dict[str, Any] = {
        "review_idx": pred.review_idx.astype(np.int32),
        "log_pi": pred.log_pi.astype(np.float64),
    }
    if pred.cdf_lo is not None and pred.cdf_hi is not None:
        cols["cdf_lo"] = pred.cdf_lo.astype(np.float64)
        cols["cdf_hi"] = pred.cdf_hi.astype(np.float64)
    table = pa.table(cols)
    out_file = out_dir / f"user_{uid}.parquet"
    tmp_file = out_dir / f"user_{uid}.parquet.tmp.{os.getpid()}"
    pq.write_table(table, tmp_file, compression="snappy")
    os.replace(tmp_file, out_file)


def _discover_common_uids(member_dirs: Sequence[Path]) -> list[int]:
    uid_sets: list[set[int]] = []
    for d in member_dirs:
        if not d.exists():
            raise FileNotFoundError(f"Missing cached propensity directory: {d}")
        uids: set[int] = set()
        for p in d.glob("user_*.parquet"):
            stem = p.stem
            if stem.startswith("user_"):
                try:
                    uids.add(int(stem[5:]))
                except ValueError:
                    continue
        uid_sets.append(uids)
    return sorted(set.intersection(*uid_sets)) if uid_sets else []


def _check_split_isolation(
    propensity_dir: Path,
    members: Sequence[str],
    val_uids: Sequence[int],
    eval_uids_by_split: dict[str, list[int]],
) -> tuple[list[int], list[int]]:
    """Ensure target evaluation splits are strictly disjoint from train and val users."""
    val_set = set(val_uids)
    train_union: set[int] = set()
    member_val_union: set[int] = set()
    for m in members:
        meta_file = _propensity_run_dir(propensity_dir, m) / "meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            train_union.update(int(u) for u in meta.get("train_user_ids", []))
            member_val_union.update(int(u) for u in meta.get("val_user_ids", []))

    for split_name, uids in eval_uids_by_split.items():
        s_set = set(uids)
        overlap_val = sorted(s_set & val_set)
        if overlap_val:
            raise ValueError(
                f"Target split {split_name!r} overlaps with stacking val_split users: {overlap_val[:10]}"
            )
        overlap_train = sorted(s_set & train_union)
        if overlap_train:
            raise ValueError(
                f"Target split {split_name!r} overlaps with base-model train users: {overlap_train[:10]}"
            )
        overlap_mval = sorted(s_set & member_val_union)
        if overlap_mval:
            raise ValueError(
                f"Target split {split_name!r} overlaps with base-model val users: {overlap_mval[:10]}"
            )
    return sorted(train_union), sorted(val_set | member_val_union)


def run_ensemble(
    *,
    members: Sequence[str],
    mode: Mode = "day",
    run_name: str = "ensemble_stack",
    propensity_dir: Path = Path("artifacts/propensity"),
    out_dir: Path | None = None,
    val_split: str | None = "val",
    splits: Sequence[str] = ("eval",),
    min_weight: float = 0.0,
    uniform: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fit linear density stacking weights on ``val_split`` and materialize cached ensemble parquets.

    Reads cached per-user parquets ``(review_idx, log_pi, cdf_lo, cdf_hi)`` for all
    ``members`` without retraining or re-running model inference.
    """
    t0 = time.perf_counter()
    member_list = list(members)
    if len(member_list) < 2:
        raise ValueError(f"At least 2 propensity members are required, got {member_list!r}")
    if len(set(member_list)) != len(member_list):
        raise ValueError(f"Duplicate members are not allowed: {member_list!r}")

    src_dir = Path(propensity_dir)
    dst_dir = src_dir if out_dir is None else Path(out_dir)

    target_splits = list(splits)
    if not target_splits:
        raise ValueError("At least one target split must be provided")

    eval_uids_by_split: dict[str, list[int]] = {}
    for sp in target_splits:
        sp_dirs = [_propensity_cache_dir(src_dir, mode, sp, m) for m in member_list]
        uids = _discover_common_uids(sp_dirs)
        if not uids:
            raise ValueError(f"No common cached users found for split={sp!r}, mode={mode!r}, members={member_list!r}")
        eval_uids_by_split[sp] = uids

    val_uids: list[int] = []
    member_val_nll: dict[str, float] = {}
    val_nll: float | None = None
    n_val_reviews = 0

    if uniform:
        alpha = np.full(len(member_list), 1.0 / len(member_list), dtype=np.float64)
        train_union, val_union = _check_split_isolation(src_dir, member_list, [], eval_uids_by_split)
    else:
        if not val_split:
            raise ValueError("val_split is required unless uniform=True")
        val_dirs = [_propensity_cache_dir(src_dir, mode, val_split, m) for m in member_list]
        val_uids = _discover_common_uids(val_dirs)
        if not val_uids:
            raise ValueError(
                f"No common cached users found for val_split={val_split!r}, mode={mode!r}, members={member_list!r}"
            )
        train_union, val_union = _check_split_isolation(src_dir, member_list, val_uids, eval_uids_by_split)

        per_member_lp: list[list[np.ndarray]] = [[] for _ in member_list]
        for uid in val_uids:
            ref_ridx: np.ndarray | None = None
            user_lps: list[np.ndarray] = []
            for d in val_dirs:
                ridx, lp, _, _ = _read_propensity_parquet(d / f"user_{uid}.parquet")
                if ref_ridx is None:
                    ref_ridx = ridx
                elif not np.array_equal(ridx, ref_ridx):
                    raise ValueError(f"Misaligned review_idx for val user {uid} under {d}")
                user_lps.append(lp)
            if ref_ridx is not None and len(ref_ridx) > 0:
                n_val_reviews += len(ref_ridx)
                for m_idx, lp in enumerate(user_lps):
                    per_member_lp[m_idx].append(lp)

        lp_matrix = np.stack([np.concatenate(chunks) for chunks in per_member_lp], axis=0)
        for m_idx, m_name in enumerate(member_list):
            member_val_nll[m_name] = float(-np.mean(lp_matrix[m_idx]))
        alpha, val_nll = fit_stacking_weights(lp_matrix, min_weight=min_weight)

    split_stats: dict[str, dict[str, Any]] = {}
    for sp in target_splits:
        sp_dirs = [_propensity_cache_dir(src_dir, mode, sp, m) for m in member_list]
        sp_out = _propensity_cache_dir(dst_dir, mode, sp, run_name)
        if overwrite and sp_out.exists():
            shutil.rmtree(sp_out)
        sp_out.mkdir(parents=True, exist_ok=True)

        done = 0
        cached = 0
        total_reviews = 0
        for uid in eval_uids_by_split[sp]:
            out_file = sp_out / f"user_{uid}.parquet"
            if out_file.exists() and not overwrite:
                cached += 1
                continue
            ref_ridx: np.ndarray | None = None
            lps: list[np.ndarray] = []
            los: list[np.ndarray | None] = []
            his: list[np.ndarray | None] = []
            for d in sp_dirs:
                ridx, lp, lo, hi = _read_propensity_parquet(d / f"user_{uid}.parquet")
                if ref_ridx is None:
                    ref_ridx = ridx
                elif not np.array_equal(ridx, ref_ridx):
                    raise ValueError(f"Misaligned review_idx for user {uid} in split={sp!r} under {d}")
                lps.append(lp)
                los.append(lo)
                his.append(hi)
            assert ref_ridx is not None
            lp_ens, lo_ens, hi_ens = combine_propensity_arrays(
                lps,
                alpha,
                cdf_lo_list=los,
                cdf_hi_list=his,
            )
            pred = PropensityOutput(review_idx=ref_ridx, log_pi=lp_ens, cdf_lo=lo_ens, cdf_hi=hi_ens)
            pred.validate(mode)
            _write_propensity_parquet(sp_out, uid, pred)
            done += 1
            total_reviews += len(ref_ridx)

        split_stats[sp] = {
            "out_dir": str(sp_out),
            "n_users": len(eval_uids_by_split[sp]),
            "done": done,
            "cached": cached,
            "total_reviews_written": total_reviews,
        }

    from propensity.runner import _git_commit_or_unknown

    run_dir = _propensity_run_dir(dst_dir, run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_map = {m: float(w) for m, w in zip(member_list, alpha, strict=True)}
    meta: dict[str, Any] = {
        "model_name": "ensemble_linear_pool",
        "run_name": run_name,
        "mode": mode,
        "members": member_list,
        "weights": weights_map,
        "uniform": bool(uniform),
        "min_weight": float(min_weight),
        "val_split": None if uniform else val_split,
        "n_val_users": len(val_uids),
        "n_val_reviews": n_val_reviews,
        "val_nll": val_nll,
        "member_val_nll": member_val_nll,
        "train_user_ids": train_union,
        "val_user_ids": val_union,
        "splits": split_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "git_commit": _git_commit_or_unknown(),
    }
    meta_path = run_dir / f"ensemble_{mode}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
