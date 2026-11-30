from __future__ import annotations

import json
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from benchmark.config import BenchmarkConfig, Mode
from benchmark.data import load_user_data
from metric import default_metrics
from metric.base import BaseMetric
from propensity.runner import load_aligned_propensity, propensity_cache_dir

SECONDS_PER_DAY = 86400.0


def extract_eval_arrays(
    revlogs: pd.DataFrame,
    *,
    mode: Mode = "day",
    max_interval_days: int = 3650,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(review_idx, y, delta_t)`` arrays across the user's full review log."""
    cids = revlogs["card_id"].to_numpy()
    ed = revlogs["elapsed_days"].to_numpy(dtype=np.float64)
    es = revlogs["elapsed_seconds"].to_numpy(dtype=np.float64)
    rat = revlogs["rating"].to_numpy(dtype=np.int32)

    seen: set[int] = set()
    is_first = np.array([(int(c) not in seen and not seen.add(int(c))) for c in cids], dtype=bool)

    if mode == "day":
        dt_all = ed
        valid_dt = (ed >= 1.0) & (ed <= float(max_interval_days))
    elif mode == "sec":
        dt_all = np.where(es > 0.0, es / SECONDS_PER_DAY, np.nan)
        valid_dt = (es > 0.0) & (dt_all <= float(max_interval_days))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    mask = (~is_first) & valid_dt
    idx = np.flatnonzero(mask).astype(np.int32)
    return idx, (rat[mask] > 1).astype(np.int8), dt_all[mask]


def _load_aligned(
    pred_file: Path,
    review_idx: np.ndarray,
    target_drs: tuple[int, ...],
) -> tuple[np.ndarray, dict[int, np.ndarray]] | None:
    if not pred_file.exists():
        return None
    cols = ["review_idx", "p_recall", *(f"I_{dr}" for dr in target_drs)]
    try:
        table = pq.read_table(pred_file, columns=cols)
    except pa.ArrowInvalid as exc:
        available = set(pq.read_schema(pred_file).names)
        missing_cols = [c for c in cols if c not in available]
        raise ValueError(
            f"Prediction file {pred_file} is missing required columns {missing_cols} "
            f"for target_drs={list(target_drs)}; re-run inference with matching target_drs."
        ) from exc
    ridx = table.column("review_idx").to_numpy(zero_copy_only=False)
    if len(ridx) == 0:
        return None

    # Fast path: strictly increasing review_idx (always true for benchmark runner outputs).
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

    p_recall = table.column("p_recall").to_numpy(zero_copy_only=False)[pos].astype(np.float64, copy=False)
    intervals = {
        dr: table.column(f"I_{dr}").to_numpy(zero_copy_only=False)[pos].astype(np.float64, copy=False)
        for dr in target_drs
    }
    return p_recall, intervals


def _init_eval_worker() -> None:
    """Prevent PyArrow/BLAS thread oversubscription inside forked eval workers."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _eval_one_user(
    task: tuple[
        int,
        Path,
        Path,
        Path,
        Path,
        Mode,
        int,
        tuple[int, ...],
        dict[str, tuple[int, int | None]],
        list[str],
        list[BaseMetric[Any]],
    ],
) -> tuple[int, str, list[str], int, dict[str, dict[str, dict[str, Any]]]]:
    (
        uid,
        data_dir,
        processed_dir,
        pred_root,
        prop_dir,
        mode,
        max_interval_days,
        target_drs,
        stages,
        algos,
        metric_list,
    ) = task
    user = load_user_data(data_dir, uid, processed_dir=processed_dir)
    idx, y, dt = extract_eval_arrays(
        user.revlogs,
        mode=mode,
        max_interval_days=max_interval_days,
    )
    if len(idx) == 0:
        return uid, "empty", [], 0, {}

    log_pi = load_aligned_propensity(prop_dir / f"user_{uid}.parquet", idx)
    if log_pi is None:
        return uid, "missing", ["__propensity__"], 0, {}

    preds = {a: _load_aligned(pred_root / a / f"user_{uid}.parquet", idx, target_drs) for a in algos}
    missing = [a for a, v in preds.items() if v is None]
    if missing:
        return uid, "missing", missing, 0, {}

    scores: dict[str, dict[str, dict[str, Any]]] = {}
    for stage, (lo, hi) in stages.items():
        smask = (idx >= lo) & (idx < hi if hi is not None else True)
        if int(smask.sum()) < 10:
            continue
        y_s = y[smask]
        dt_s = dt[smask]
        lp_s = log_pi[smask]
        stage_scores: dict[str, dict[str, Any]] = {}
        for algo in algos:
            p_all, i_all = preds[algo]  # type: ignore[misc]
            p_s = p_all[smask]
            i_slice = {dr: i_all[dr][smask] for dr in target_drs}
            stage_scores[algo] = {
                m.name: m.score_user(
                    y=y_s,
                    delta_t=dt_s,
                    p_recall=p_s,
                    intervals=i_slice,
                    log_pi=lp_s,
                )
                for m in metric_list
            }
        scores[stage] = stage_scores
    if not scores:
        return uid, "empty", [], 0, {}
    return uid, "ok", [], len(idx), scores


def evaluate_predictions(
    cfg: BenchmarkConfig,
    *,
    propensity: str,
    split: str = "dev",
    mode: Mode = "day",
    algos: list[str] | None = None,
    clip_max: float = 20.0,
    predictions_dir: Path | None = None,
    metrics: Sequence[BaseMetric[Any]] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Evaluate cached predictions using IPS-EQS (propensity required), LogLoss, and AUC."""
    pred_root = (
        Path(predictions_dir)
        if predictions_dir is not None
        else cfg.artifacts_dir / "predictions" / mode / split
    )
    if algos is None:
        if not pred_root.exists():
            raise FileNotFoundError(f"No predictions directory found: {pred_root}")
        algos = sorted(p.name for p in pred_root.iterdir() if p.is_dir())
    if not algos:
        raise ValueError(f"No algorithms found to evaluate under {pred_root}")

    prop_dir = propensity_cache_dir(cfg.artifacts_dir / "propensity", mode, split, propensity)
    if not prop_dir.exists():
        raise FileNotFoundError(
            f"No cached propensity parquets found under {prop_dir}. "
            f"Run 'srs-propensity infer --config configs/propensity/<family>/default.toml --split {split} --mode {mode}' first."
        )

    if metrics is not None:
        metric_list = list(metrics)
    else:
        metric_list = list(
            default_metrics(
                cfg.target_drs,
                mode=mode,
                clip_max=clip_max,
                max_interval_days=cfg.max_interval_days,
                n_resamples=cfg.bootstrap_samples,
                confidence_level=cfg.confidence_level,
                seed=cfg.seed,
            )
        )

    collected: dict[str, dict[str, dict[str, list[Any]]]] = {
        stage: {algo: {m.name: [] for m in metric_list} for algo in algos}
        for stage in cfg.stages
    }

    user_ids = cfg.load_user_ids(split)
    n_workers = cfg.workers if workers is None else workers
    tasks = [
        (
            uid,
            cfg.data_dir,
            cfg.processed_dir,
            pred_root,
            prop_dir,
            mode,
            cfg.max_interval_days,
            cfg.target_drs,
            cfg.stages,
            algos,
            metric_list,
        )
        for uid in user_ids
    ]

    if n_workers > 1 and len(tasks) > 1:
        # Warm up Numba-jitted AUC helper in parent before forking workers.
        for m in metric_list:
            if m.name == "auc":
                m.score_user(y=np.array([0, 1], dtype=np.int8), p_recall=np.array([0.2, 0.8], dtype=np.float64))
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_eval_worker) as pool:
            results = list(pool.map(_eval_one_user, tasks, chunksize=max(1, len(tasks) // (n_workers * 4))))
    else:
        results = [_eval_one_user(t) for t in tasks]

    users_eval, total_rev = 0, 0
    users_skipped_empty = 0
    missing_by_algo: dict[str, list[int]] = {a: [] for a in algos}
    missing_propensity: list[int] = []
    for uid, status, missing, n_rev, scores in results:
        if status == "empty":
            users_skipped_empty += 1
            continue
        if status == "missing":
            for a in missing:
                if a == "__propensity__":
                    missing_propensity.append(uid)
                else:
                    missing_by_algo[a].append(uid)
            continue
        users_eval += 1
        total_rev += n_rev
        for stage, stage_scores in scores.items():
            for algo, algo_scores in stage_scores.items():
                for m_name, val in algo_scores.items():
                    collected[stage][algo][m_name].append(val)

    skipped_missing = {a: len(uids) for a, uids in missing_by_algo.items() if uids}
    if missing_propensity:
        skipped_missing["__propensity__"] = len(missing_propensity)
    if skipped_missing:
        import warnings

        details = ", ".join(f"{a}={n}" for a, n in sorted(skipped_missing.items()))
        warnings.warn(
            f"Skipped users due to missing/misaligned parquets ({mode}/{split}): {details}",
            stacklevel=2,
        )

    meta: dict[str, Any] = {
        "mode": mode,
        "split": split,
        "propensity": propensity,
        "clip_max": clip_max,
        "target_drs": list(cfg.target_drs),
        "primary_dr": cfg.primary_dr,
        "n_users_requested": len(user_ids),
        "n_users_evaluated": users_eval,
        "n_users_skipped_empty": users_skipped_empty,
        "n_users_skipped_missing": skipped_missing,
        "total_test_reviews": total_rev,
    }

    summary: dict[str, Any] = {
        "meta": meta,
        "stages": {
            stage: {
                algo: {m.name: m.aggregate(collected[stage][algo][m.name]) for m in metric_list}
                for algo in algos
            }
            for stage in cfg.stages
        },
    }

    out_dir = cfg.results_dir(mode, split)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{propensity}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
