from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.data import PROCESSED_COLUMNS, UserDataPreprocessor, load_user_data


def _write_fake_raw_user(raw_dir: Path, user_id: int) -> None:
    # Unsorted review_time on purpose to verify sorting
    rev = pd.DataFrame({
        "card_id": [100, 200, 100, 300],
        "day_offset": [1, 0, 0, 2],
        "rating": [3, 1, 3, 0],  # rating=0 is invalid and must be filtered out
        "state": [1, 0, 0, 0],
        "duration": [5000, 4000, 3000, 2000],
        "elapsed_days": [1, -1, -1, -1],
        "elapsed_seconds": [86400, -1, -1, -1],
        "review_time": [2000, 1500, 1000, 3000],
    })
    cards = pd.DataFrame({
        "card_id": [100, 200],
        "note_id": [10, 20],
        "deck_id": [1, 2],
    })
    decks = pd.DataFrame({
        "deck_id": [1, 2],
        "parent_id": [0, 1],
        "preset_id": [7, 8],
    })
    for kind, df in [("revlogs", rev), ("cards", cards), ("decks", decks)]:
        d = raw_dir / kind / f"user_id={user_id}"
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "data.parquet", index=False)


def test_preprocessor_schema_sorting_cache_and_resume(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    _write_fake_raw_user(raw_dir, 1)
    _write_fake_raw_user(raw_dir, 2)

    prep = UserDataPreprocessor(raw_dir=raw_dir, processed_dir=proc_dir)
    assert prep.discover_user_ids() == [1, 2]

    # First run processes user 1
    s1 = prep.process_user(1)
    assert s1.status == "done"
    assert s1.n_reviews == 3  # rating=0 filtered out
    assert prep.is_cached(1)
    assert not list(proc_dir.glob("*.tmp"))

    # Second call hits cache
    s1_again = prep.process_user(1)
    assert s1_again.status == "cached"

    # Batch resume: user 1 cached, user 2 newly processed
    summary = prep.process_all(workers=1)
    assert summary == {"total": 2, "done": 1, "cached": 1, "empty": 0}
    assert prep.stats_path().exists()

    # Verify schema, sorting, and joined columns via loader
    user = load_user_data(raw_dir, 1, processed_dir=proc_dir)
    assert tuple(user.revlogs.columns) == PROCESSED_COLUMNS
    assert user.revlogs["review_time"].tolist() == [1000, 1500, 2000]
    assert user.revlogs["preset_id"].tolist() == [7, 8, 7]
    assert user.revlogs["rating"].dtype == np.int8
