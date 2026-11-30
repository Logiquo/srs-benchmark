from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchmark.config import load_config
from benchmark.evaluate import _load_aligned, extract_eval_arrays


def test_extract_eval_arrays_day_and_sec_modes():
    df = pd.DataFrame({
        "card_id": [0, 0, 0, 0],
        "day_offset": [0, 0, 10, 220],
        "elapsed_days": [-1, 0, 10, 210],
        "elapsed_seconds": [-1, 3600, 864000, 210 * 86400],
        "rating": [3, 3, 3, 1],
        "state": [0, 1, 2, 2],
        "duration": [1000, 1000, 1000, 1000],
    })

    idx_day, y_day, dt_day = extract_eval_arrays(df, mode="day")
    assert idx_day.tolist() == [2, 3]
    assert y_day.tolist() == [1, 0]
    assert dt_day.tolist() == [10.0, 210.0]

    idx_sec, y_sec, dt_sec = extract_eval_arrays(df, mode="sec")
    assert idx_sec.tolist() == [1, 2, 3]
    assert y_sec.tolist() == [1, 1, 0]
    assert np.isclose(dt_sec[0], 3600 / 86400.0)
    assert np.isclose(dt_sec[1], 10.0)
    assert np.isclose(dt_sec[2], 210.0)


def test_split_files_integrity_and_disjointness():
    cfg = load_config("configs/benchmark.toml")
    eval_ids = cfg.load_user_ids("eval")
    dev_ids = cfg.load_user_ids("dev")
    assert len(eval_ids) == 1000
    assert len(set(eval_ids)) == 1000
    assert all(uid < 5000 for uid in eval_ids)
    assert len(dev_ids) == 10
    assert set(dev_ids).issubset(set(eval_ids))

    for pretrain_split in ("pretrain_500_50_train", "pretrain_500_50_val"):
        if (cfg.splits_dir / f"{pretrain_split}.txt").exists():
            pt_ids = set(cfg.load_user_ids(pretrain_split))
            assert pt_ids.isdisjoint(eval_ids)


def test_load_aligned_raises_clear_error_on_missing_dr_column(tmp_path: Path):
    pred_file = tmp_path / "user_1.parquet"
    pq.write_table(
        pa.table({
            "review_idx": np.array([1, 2], dtype=np.int32),
            "p_recall": np.array([0.8, 0.9], dtype=np.float32),
            "I_90": np.array([5.0, 10.0], dtype=np.float32),
        }),
        pred_file,
    )
    with pytest.raises(ValueError, match="missing required columns.*I_80"):
        _load_aligned(pred_file, np.array([1, 2], dtype=np.int32), (80, 90))
