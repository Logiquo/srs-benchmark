from __future__ import annotations

import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from algorithm.base import PredictionOutput
from algorithm.registry import create_scheduler
from benchmark.config import BenchmarkConfig, Mode
from benchmark.data import load_user_data


def save_prediction_parquet(out_path: Path, pred: PredictionOutput, target_drs: tuple[int, ...]) -> None:
    pred.validate(target_drs)
    data: dict[str, np.ndarray] = {
        "review_idx": pred.review_idx.astype(np.int32),
        "p_recall": pred.p_recall.astype(np.float32),
    }
    for dr in target_drs:
        data[f"I_{dr}"] = pred.intervals[dr].astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pd.DataFrame(data).to_parquet(tmp_path, index=False)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _infer_one_user(
    algo_name: str,
    user_id: int,
    data_dir: Path,
    processed_dir: Path,
    out_path: Path,
    target_drs: tuple[int, ...],
    mode: Mode,
    overwrite: bool,
) -> tuple[int, str, int]:
    if out_path.exists() and not overwrite:
        return user_id, "skipped", 0
    scheduler = create_scheduler(algo_name)
    if mode not in scheduler.supported_modes:
        raise ValueError(f"Scheduler {algo_name!r} does not support mode={mode!r}")
    user = load_user_data(data_dir, user_id, processed_dir=processed_dir)
    pred = scheduler.predict_user(user, list(target_drs), mode)
    save_prediction_parquet(out_path, pred, target_drs)
    return user_id, "done", len(pred.review_idx)


def run_inference(
    cfg: BenchmarkConfig,
    *,
    algo_name: str,
    split: str = "dev",
    mode: Mode = "day",
    workers: int | None = None,
    overwrite: bool | None = None,
) -> dict[str, int | str]:
    """Run prequential inference for one registered scheduler across a user split."""
    user_ids = cfg.load_user_ids(split)
    if not user_ids:
        raise ValueError(f"No user IDs found in split {split!r}")

    out_dir = cfg.predictions_dir(mode, split, algo_name)
    n_workers = workers if workers is not None else cfg.workers
    do_overwrite = cfg.overwrite if overwrite is None else overwrite
    if do_overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    done_cnt = 0
    skip_cnt = 0
    total_preds = 0

    if n_workers <= 1:
        for uid in tqdm(user_ids, desc=f"{algo_name} ({mode}/{split})"):
            _, status, n_p = _infer_one_user(
                algo_name, uid, cfg.data_dir, cfg.processed_dir, out_dir / f"user_{uid}.parquet", cfg.target_drs, mode, do_overwrite
            )
            if status == "done":
                done_cnt += 1
                total_preds += n_p
            else:
                skip_cnt += 1
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [
                ex.submit(
                    _infer_one_user,
                    algo_name,
                    uid,
                    cfg.data_dir,
                    cfg.processed_dir,
                    out_dir / f"user_{uid}.parquet",
                    cfg.target_drs,
                    mode,
                    do_overwrite,
                )
                for uid in user_ids
            ]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{algo_name} ({mode}/{split})"):
                _, status, n_p = fut.result()
                if status == "done":
                    done_cnt += 1
                    total_preds += n_p
                else:
                    skip_cnt += 1

    return {
        "algo": algo_name,
        "mode": mode,
        "split": split,
        "users_done": done_cnt,
        "users_skipped": skip_cnt,
        "total_predictions_written": total_preds,
    }
