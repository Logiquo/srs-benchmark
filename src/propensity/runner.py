from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from benchmark.config import Mode
from benchmark.data import load_user_data
from propensity.base import PropensityRunConfig, PropensitySpec
from propensity.bins import SECONDS_PER_DAY
from propensity.registry import get_propensity_spec, load_propensity
from propensity.sanity import (
    GateResult,
    check_gate1_split_isolation,
    check_gate2_causality,
    check_gate3_normalization,
    check_gate4_synthetic_oracle,
    check_gate5_calibration_and_ess,
    check_gate6_cross_propensity_agreement,
)


def _weights_fingerprint(weights_path: Path, *, model_name: str, mode: Mode, max_interval_days: int) -> dict[str, Any]:
    h = hashlib.sha256()
    with weights_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "weights_sha256": h.hexdigest(),
        "model": model_name,
        "mode": mode,
        "max_interval_days": int(max_interval_days),
    }


def _git_commit_or_unknown() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _delta_t_at_indices(revlogs: pd.DataFrame, review_idx: np.ndarray, mode: Mode) -> np.ndarray:
    """Extract observed elapsed times (in days) at exact ``review_idx`` positions."""
    if mode == "day":
        return revlogs["elapsed_days"].to_numpy(dtype=np.float64)[review_idx]
    if mode == "sec":
        return revlogs["elapsed_seconds"].to_numpy(dtype=np.float64)[review_idx] / SECONDS_PER_DAY
    raise ValueError(f"Unsupported mode: {mode!r}")


def propensity_run_dir(out_dir: Path, run_name: str) -> Path:
    return out_dir / "runs" / run_name


def propensity_cache_dir(out_dir: Path, mode: Mode, split: str, run_name: str) -> Path:
    return out_dir / mode / split / run_name


def load_aligned_propensity(propensity_file: Path, review_idx: np.ndarray) -> np.ndarray | None:
    """Load ``log_pi`` aligned to ``review_idx`` from a cached propensity parquet."""
    if not propensity_file.exists():
        return None
    table = pq.read_table(propensity_file, columns=["review_idx", "log_pi"])
    ridx = table.column("review_idx").to_numpy(zero_copy_only=False)
    if len(ridx) == 0:
        return None
    if len(ridx) == 1 or bool(np.all(ridx[1:] > ridx[:-1])):
        pos = np.searchsorted(ridx, review_idx)
        if np.any(pos >= len(ridx)) or not bool(np.all(ridx[pos] == review_idx)):
            return None
    else:
        order = np.argsort(ridx)
        ridx_sorted = ridx[order]
        pos_s = np.searchsorted(ridx_sorted, review_idx)
        if np.any(pos_s >= len(ridx_sorted)) or not bool(np.all(ridx_sorted[pos_s] == review_idx)):
            return None
        pos = order[pos_s]
    return table.column("log_pi").to_numpy(zero_copy_only=False)[pos].astype(np.float64, copy=False)


def _resolve_hyperparams(spec: PropensitySpec, cfg: PropensityRunConfig) -> dict[str, Any]:
    for locked_key in spec.locked_hyperparams:
        if locked_key in cfg.hyperparams and cfg.hyperparams[locked_key] != spec.hyperparams.get(locked_key):
            raise ValueError(
                f"Config cannot override structural hyperparameter {locked_key!r} for {spec.name!r} "
                f"(expected {spec.hyperparams.get(locked_key)!r}, got {cfg.hyperparams[locked_key]!r})."
            )
    return {**spec.hyperparams, **cfg.hyperparams}


def run_train(cfg: PropensityRunConfig) -> Path:
    """Unified, model-agnostic propensity training entry point (mirrors ``training.runner``)."""
    t0 = time.perf_counter()
    train_set = set(cfg.train_user_ids)
    val_set = set(cfg.val_user_ids)
    eval_set = set(cfg.eval_user_ids)
    if not train_set.isdisjoint(val_set):
        overlap = sorted(train_set & val_set)[:10]
        raise ValueError(f"train_user_ids and val_user_ids must be disjoint; overlap: {overlap}")
    if not train_set.isdisjoint(eval_set):
        overlap = sorted(train_set & eval_set)[:10]
        raise ValueError(f"train_user_ids and eval_user_ids must be disjoint; overlap: {overlap}")
    if not val_set.isdisjoint(eval_set):
        overlap = sorted(val_set & eval_set)[:10]
        raise ValueError(f"val_user_ids and eval_user_ids must be disjoint; overlap: {overlap}")

    spec = get_propensity_spec(cfg.model_name)
    hp = _resolve_hyperparams(spec, cfg)
    policy, fit_metrics = spec.train_fn(cfg, hp)

    run_name = cfg.run_name or spec.name
    run_dir = propensity_run_dir(cfg.out_dir, run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg.config_path is not None and cfg.config_path.exists():
        shutil.copy2(cfg.config_path, run_dir / f"config{cfg.config_path.suffix}")

    weights_path = run_dir / spec.weights_filename
    policy.save(weights_path)

    meta = {
        "model_name": spec.name,
        "run_name": run_name,
        "family": spec.family,
        "supported_modes": list(spec.supported_modes),
        "weights_filename": spec.weights_filename,
        "hyperparams": hp,
        "train_user_ids": list(cfg.train_user_ids),
        "val_user_ids": list(cfg.val_user_ids),
        "n_train_rows": fit_metrics.get("n_train_rows"),
        "n_val_rows": fit_metrics.get("n_val_rows"),
        "best_val_sec_nll": fit_metrics.get("best_val_sec_nll"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "git_commit": _git_commit_or_unknown(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return weights_path


def _load_trained_policy(cfg: PropensityRunConfig) -> tuple[Any, str]:
    spec = get_propensity_spec(cfg.model_name)
    run_name = cfg.run_name or spec.name
    weights_path = propensity_run_dir(cfg.out_dir, run_name) / spec.weights_filename
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Trained propensity weights not found at {weights_path}. Run 'srs-propensity train --config ...' first."
        )
    load_kwargs: dict[str, Any] = {"n_jobs": cfg.num_workers} if spec.family == "lgbm" else {"device": cfg.device}
    return load_propensity(spec.name, weights_path, **load_kwargs), run_name


_CPU_INFER_POLICY: Any = None


def _init_cpu_infer_worker(model_name: str, family: str, weights_path: str, threads_per_proc: int) -> None:
    global _CPU_INFER_POLICY
    load_kwargs: dict[str, Any] = {"n_jobs": threads_per_proc} if family == "lgbm" else {"device": "cpu"}
    _CPU_INFER_POLICY = load_propensity(model_name, Path(weights_path), **load_kwargs)


def _write_propensity_parquet(out_dir: Path, uid: int, pred: Any) -> None:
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


def _cpu_infer_one_user(
    task: tuple[int, Path, Path, Path, Mode, int],
) -> str:
    uid, data_dir, processed_dir, out_dir, mode, max_interval_days = task
    user = load_user_data(data_dir, uid, processed_dir=processed_dir)
    pred = _CPU_INFER_POLICY.predict_log_density(user, mode, max_interval_days=max_interval_days)
    pred.validate(mode)
    if len(pred.review_idx) == 0:
        return "empty"
    _write_propensity_parquet(out_dir, uid, pred)
    return "done"


def run_infer(
    cfg: PropensityRunConfig,
    *,
    mode: Mode = "day",
    split_name: str = "eval",
    user_ids: tuple[int, ...] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run causal propensity inference and cache per-user parquet files."""
    t0 = time.perf_counter()
    spec = get_propensity_spec(cfg.model_name)
    run_name = cfg.run_name or spec.name
    weights_path = propensity_run_dir(cfg.out_dir, run_name) / spec.weights_filename
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Trained propensity weights not found at {weights_path}. Run 'srs-propensity train --config ...' first."
        )
    uids = cfg.eval_user_ids if user_ids is None else user_ids

    out_dir = propensity_cache_dir(cfg.out_dir, mode, split_name, run_name)
    fp_file = out_dir / ".weights_fingerprint.json"
    expected_fp = _weights_fingerprint(
        weights_path,
        model_name=cfg.model_name,
        mode=mode,
        max_interval_days=cfg.max_interval_days,
    )
    weights_mtime_ns = weights_path.stat().st_mtime_ns

    # Invalidate cache automatically if weights or inference config changed since cache creation.
    cache_stale = False
    if out_dir.exists() and not overwrite and fp_file.exists():
        try:
            saved_fp = json.loads(fp_file.read_text(encoding="utf-8"))
            if saved_fp != expected_fp:
                cache_stale = True
        except (OSError, ValueError):
            cache_stale = True

    effective_overwrite = overwrite or cache_stale
    if effective_overwrite:
        if user_ids is None:
            if out_dir.exists():
                shutil.rmtree(out_dir)
        else:
            for uid in uids:
                (out_dir / f"user_{uid}.parquet").unlink(missing_ok=True)
            fp_file.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    todo_uids: list[int] = []
    cached = 0
    for uid in uids:
        out_file = out_dir / f"user_{uid}.parquet"
        if out_file.exists() and not effective_overwrite:
            # For legacy caches without a fingerprint file, fall back to mtime comparison.
            if not fp_file.exists() and out_file.stat().st_mtime_ns < weights_mtime_ns:
                todo_uids.append(uid)
            else:
                cached += 1
        else:
            todo_uids.append(uid)

    done = 0
    empty = 0
    if todo_uids:
        if cfg.device == "cpu" and cfg.num_workers >= 4 and len(todo_uids) > 1:
            threads_per_proc = 4
            n_procs = max(1, cfg.num_workers // threads_per_proc)
            tasks = [
                (uid, cfg.data_dir, cfg.processed_dir, out_dir, mode, cfg.max_interval_days)
                for uid in todo_uids
            ]
            with ProcessPoolExecutor(
                max_workers=n_procs,
                initializer=_init_cpu_infer_worker,
                initargs=(spec.name, spec.family, str(weights_path), threads_per_proc),
            ) as pool:
                for status in pool.map(_cpu_infer_one_user, tasks, chunksize=4):
                    if status == "done":
                        done += 1
                    else:
                        empty += 1
        else:
            policy, _ = _load_trained_policy(cfg)

            def _load_user(uid: int) -> tuple[int, Any]:
                return uid, load_user_data(cfg.data_dir, uid, processed_dir=cfg.processed_dir)

            io_workers = min(8, max(1, cfg.num_workers))
            with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
                for uid, user in io_pool.map(_load_user, todo_uids):
                    pred = policy.predict_log_density(user, mode, max_interval_days=cfg.max_interval_days)
                    pred.validate(mode)
                    if len(pred.review_idx) == 0:
                        empty += 1
                        continue
                    _write_propensity_parquet(out_dir, uid, pred)
                    done += 1

    fp_file.write_text(json.dumps(expected_fp, indent=2), encoding="utf-8")

    return {
        "model": cfg.model_name,
        "run_name": run_name,
        "mode": mode,
        "split": split_name,
        "out_dir": str(out_dir),
        "done": done,
        "cached": cached,
        "empty": empty,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_check(
    cfg: PropensityRunConfig,
    *,
    mode: Mode = "day",
    split_name: str = "eval",
    compare_run: str | None = None,
    n_calib_users: int | None = None,
    clip_max: float = 20.0,
    primary_dr: int = 90,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the 6 anti-cheating and calibration sanity gates on a trained propensity run."""
    policy, run_name = _load_trained_policy(cfg)
    eval_uids = cfg.eval_user_ids

    results: list[GateResult] = [check_gate1_split_isolation(policy, eval_uids)]

    sample_user = None
    for uid in eval_uids[:50]:
        u = load_user_data(cfg.data_dir, uid, processed_dir=cfg.processed_dir)
        if len(u.revlogs) >= 40:
            sample_user = u
            break
    if sample_user is None:
        raise RuntimeError(f"No user with >= 40 reviews found in eval split {split_name!r}")

    results.append(check_gate2_causality(policy, sample_user, mode))
    results.append(check_gate3_normalization(policy, sample_user, mode, max_interval_days=cfg.max_interval_days))
    results.append(check_gate4_synthetic_oracle(dr=primary_dr, clip_max=clip_max, seed=cfg.seed))

    # Gate 5 always reads from cached inference parquets; build any missing cache first.
    calib_uids = eval_uids if n_calib_users is None else eval_uids[:n_calib_users]
    run_infer(cfg, mode=mode, split_name=split_name, user_ids=calib_uids, overwrite=False)
    cache_dir = propensity_cache_dir(cfg.out_dir, mode, split_name, run_name)

    def _load_cached_gate5(
        uid: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None] | None:
        pfile = cache_dir / f"user_{uid}.parquet"
        if not pfile.exists():
            return None
        table = pq.read_table(pfile)
        ridx = table.column("review_idx").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        if len(ridx) == 0:
            return None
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
        u = load_user_data(cfg.data_dir, uid, processed_dir=cfg.processed_dir)
        dt_days = _delta_t_at_indices(u.revlogs, ridx, mode)
        return lp, dt_days, lo, hi

    lp_list: list[np.ndarray] = []
    dt_list: list[np.ndarray] = []
    lo_list: list[np.ndarray | None] = []
    hi_list: list[np.ndarray | None] = []
    io_workers = min(8, max(1, cfg.num_workers))
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for item in pool.map(_load_cached_gate5, calib_uids):
            if item is None:
                continue
            lp, dt_days, lo, hi = item
            lp_list.append(lp)
            dt_list.append(dt_days)
            lo_list.append(lo)
            hi_list.append(hi)

    results.append(
        check_gate5_calibration_and_ess(
            lp_list,
            dt_list,
            lo_list,
            hi_list,
            mode=mode,
            clip_max=clip_max,
            seed=cfg.seed,
        )
    )

    if compare_run is not None:
        res_root = results_dir or (cfg.out_dir.parent / "results" / mode / split_name)
        f_a = res_root / f"summary_{run_name}.json"
        f_b = res_root / f"summary_{compare_run}.json"
        if f_a.exists() and f_b.exists():
            sa = json.loads(f_a.read_text(encoding="utf-8"))
            sb = json.loads(f_b.read_text(encoding="utf-8"))
            meta_a = sa.get("meta", {})
            meta_b = sb.get("meta", {})
            meta_errors: list[str] = []
            for label, meta, expected_prop in ((run_name, meta_a, run_name), (compare_run, meta_b, compare_run)):
                if meta.get("mode") != mode:
                    meta_errors.append(f"{label}: meta.mode={meta.get('mode')!r} != {mode!r}")
                if meta.get("split") != split_name:
                    meta_errors.append(f"{label}: meta.split={meta.get('split')!r} != {split_name!r}")
                if meta.get("propensity") is not None and meta.get("propensity") != expected_prop:
                    meta_errors.append(
                        f"{label}: meta.propensity={meta.get('propensity')!r} != {expected_prop!r}"
                    )
            if meta_errors:
                results.append(
                    GateResult(
                        gate="gate6_cross_propensity_agreement",
                        passed=False,
                        details={"error": "Summary metadata mismatch: " + "; ".join(meta_errors)},
                    )
                )
            else:
                dr_key = str(primary_dr)
                scores_a = {
                    algo: vals["scheduling"][dr_key]["skill"]
                    for algo, vals in sa["stages"]["all"].items()
                    if "scheduling" in vals and dr_key in vals["scheduling"]
                }
                scores_b = {
                    algo: vals["scheduling"][dr_key]["skill"]
                    for algo, vals in sb["stages"]["all"].items()
                    if "scheduling" in vals and dr_key in vals["scheduling"]
                }
                results.append(check_gate6_cross_propensity_agreement(scores_a, scores_b))
        else:
            results.append(
                GateResult(
                    gate="gate6_cross_propensity_agreement",
                    passed=False,
                    details={"error": f"Run eval for both {run_name!r} and {compare_run!r} first ({f_a}, {f_b})"},
                )
            )

    return {
        "model": cfg.model_name,
        "run_name": run_name,
        "mode": mode,
        "split": split_name,
        "all_passed": all(r.passed for r in results),
        "gates": {r.gate: {"passed": r.passed, **r.details} for r in results},
    }
