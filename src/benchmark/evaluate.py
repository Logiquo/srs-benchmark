from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from benchmark.config import BenchmarkConfig, Mode
from benchmark.data import load_user_data
from metric import default_metrics
from metric.base import BaseMetric

SECONDS_PER_DAY = 86400.0


def compute_delta_lapse(card_ids: np.ndarray, time_axis: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    """Cumulative elapsed time from prior review of the same card to earliest lapse >= i (+inf if never)."""
    n = len(card_ids)
    prev_time = np.full(n, np.nan, dtype=np.float64)
    last_t: dict[int, float] = {}
    for i in range(n):
        c = int(card_ids[i])
        if c in last_t:
            prev_time[i] = last_t[c]
        last_t[c] = float(time_axis[i])

    next_lapse = np.full(n, np.inf, dtype=np.float64)
    earliest: dict[int, float] = {}
    for i in range(n - 1, -1, -1):
        c = int(card_ids[i])
        if int(ratings[i]) == 1:
            earliest[c] = float(time_axis[i])
        if c in earliest:
            next_lapse[i] = earliest[c]
    return next_lapse - prev_time


def extract_eval_arrays(
    revlogs: pd.DataFrame,
    *,
    mode: Mode = "day",
    follow_up_days: int = 180,
    max_interval_days: int = 3650,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(review_idx, y, delta_t, delta_lapse)`` arrays for unbiased evaluation."""
    cids = revlogs["card_id"].to_numpy()
    days = revlogs["day_offset"].to_numpy(dtype=np.float64)
    ed = revlogs["elapsed_days"].to_numpy(dtype=np.float64)
    es = revlogs["elapsed_seconds"].to_numpy(dtype=np.float64)
    rat = revlogs["rating"].to_numpy(dtype=np.int32)

    seen: set[int] = set()
    is_first = np.array([(int(c) not in seen and not seen.add(int(c))) for c in cids], dtype=bool)

    if mode == "day":
        dt_all = ed
        valid_dt = (ed >= 1.0) & (ed <= float(max_interval_days))
        dl_all = compute_delta_lapse(cids, days, rat)
    elif mode == "sec":
        dt_all = np.where(es > 0.0, es / SECONDS_PER_DAY, np.nan)
        valid_dt = (es > 0.0) & (dt_all <= float(max_interval_days))
        cum = np.zeros(len(cids), dtype=np.float64)
        card_t: dict[int, float] = {}
        for i in range(len(cids)):
            c = int(cids[i])
            card_t[c] = 0.0 if c not in card_t else card_t[c] + (es[i] / SECONDS_PER_DAY if es[i] > 0 else max(ed[i], 0.0))
            cum[i] = card_t[c]
        dl_all = compute_delta_lapse(cids, cum, rat)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    in_horizon = (days <= days.max() - follow_up_days) if (follow_up_days > 0 and len(days) > 0) else np.ones(len(days), dtype=bool)
    mask = (~is_first) & valid_dt & in_horizon
    idx = np.flatnonzero(mask).astype(np.int32)
    return idx, (rat[mask] > 1).astype(np.int8), dt_all[mask], dl_all[mask]


def _load_aligned(pred_file: Any, review_idx: np.ndarray, target_drs: tuple[int, ...]) -> tuple[np.ndarray, dict[int, np.ndarray]] | None:
    if not pred_file.exists():
        return None
    df = pd.read_parquet(pred_file).set_index("review_idx")
    if not np.isin(review_idx, df.index.to_numpy()).all():
        return None
    sub = df.loc[review_idx]
    return sub["p_recall"].to_numpy(dtype=np.float64), {dr: sub[f"I_{dr}"].to_numpy(dtype=np.float64) for dr in target_drs}


def evaluate_predictions(
    cfg: BenchmarkConfig,
    *,
    split: str = "dev",
    mode: Mode = "day",
    algos: list[str] | None = None,
    follow_up_days: int | None = None,
    metrics: Sequence[BaseMetric[Any]] | None = None,
) -> dict[str, Any]:
    """Metric-agnostic evaluator: aligns arrays, delegates per-user scoring & aggregation to metrics."""
    horizon = cfg.follow_up_days if follow_up_days is None else follow_up_days
    pred_root = cfg.artifacts_dir / "predictions" / mode / split
    if algos is None:
        if not pred_root.exists():
            raise FileNotFoundError(f"No predictions directory found: {pred_root}")
        algos = sorted(p.name for p in pred_root.iterdir() if p.is_dir())
    if not algos:
        raise ValueError(f"No algorithms found to evaluate under {pred_root}")

    metric_list = metrics or default_metrics(
        cfg.target_drs,
        n_resamples=cfg.bootstrap_samples,
        confidence_level=cfg.confidence_level,
        seed=cfg.seed,
    )
    collected: dict[str, dict[str, dict[str, list[Any]]]] = {
        stage: {algo: {m.name: [] for m in metric_list} for algo in algos}
        for stage in cfg.stages
    }

    user_ids = cfg.load_user_ids(split)
    users_eval, total_rev = 0, 0
    users_skipped_empty = 0
    missing_by_algo: dict[str, list[int]] = {a: [] for a in algos}
    for uid in user_ids:
        user = load_user_data(cfg.data_dir, uid, processed_dir=cfg.processed_dir)
        idx, y, dt, dl = extract_eval_arrays(user.revlogs, mode=mode, follow_up_days=horizon, max_interval_days=cfg.max_interval_days)
        if len(idx) == 0:
            users_skipped_empty += 1
            continue

        preds = {a: _load_aligned(pred_root / a / f"user_{uid}.parquet", idx, cfg.target_drs) for a in algos}
        missing = [a for a, v in preds.items() if v is None]
        if missing:
            for a in missing:
                missing_by_algo[a].append(uid)
            continue

        users_eval += 1
        total_rev += len(idx)

        for stage, (lo, hi) in cfg.stages.items():
            smask = (idx >= lo) & (idx < hi if hi is not None else True)
            if smask.sum() < 10:
                continue
            for algo in algos:
                p_all, i_all = preds[algo]  # type: ignore[misc]
                i_slice = {dr: i_all[dr][smask] for dr in cfg.target_drs}
                for m in metric_list:
                    collected[stage][algo][m.name].append(
                        m.score_user(y=y[smask], delta_t=dt[smask], delta_lapse=dl[smask], p_recall=p_all[smask], intervals=i_slice)
                    )

    skipped_missing = {a: len(uids) for a, uids in missing_by_algo.items() if uids}
    if skipped_missing:
        import warnings

        details = ", ".join(f"{a}={n}" for a, n in sorted(skipped_missing.items()))
        warnings.warn(
            f"Skipped users due to missing/misaligned prediction parquets ({mode}/{split}): {details}",
            stacklevel=2,
        )

    summary: dict[str, Any] = {
        "meta": {
            "mode": mode,
            "split": split,
            "follow_up_days": horizon,
            "target_drs": list(cfg.target_drs),
            "primary_dr": cfg.primary_dr,
            "n_users_requested": len(user_ids),
            "n_users_evaluated": users_eval,
            "n_users_skipped_empty": users_skipped_empty,
            "n_users_skipped_missing": skipped_missing,
            "total_test_reviews": total_rev,
        },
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
    (out_dir / f"summary_h{horizon}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
