from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

PROCESSED_COLUMNS: tuple[str, ...] = (
    "card_id",
    "note_id",
    "deck_id",
    "parent_id",
    "preset_id",
    "review_time",
    "day_offset",
    "elapsed_days",
    "elapsed_seconds",
    "rating",
    "state",
    "duration",
)


@dataclass(frozen=True)
class UserData:
    """Cleaned, chronologically sorted observable review history for a single user."""

    user_id: int
    revlogs: pd.DataFrame


@dataclass(frozen=True)
class UserProcessSummary:
    user_id: int
    status: str  # "done" | "cached" | "empty"
    n_reviews: int = 0
    span_days: int = 0
    pass_rate: float = float("nan")


def _read_raw_partition(raw_dir: Path, kind: str, user_id: int) -> pd.DataFrame | None:
    part_dir = raw_dir / kind / f"user_id={user_id}"
    if not part_dir.exists():
        return None
    df = pd.read_parquet(part_dir)
    if "user_id" in df.columns:
        df = df.drop(columns=["user_id"])
    return df


def _process_one_worker(
    raw_dir: Path,
    processed_dir: Path,
    user_id: int,
    overwrite: bool,
) -> UserProcessSummary:
    prep = UserDataPreprocessor(raw_dir=raw_dir, processed_dir=processed_dir)
    return prep.process_user(user_id, overwrite=overwrite)


class UserDataPreprocessor:
    """Clean, join, sort, and cache raw Anki 10k revlogs into single per-user Parquet files.

    Features:
    - Merges ``revlogs``, ``cards``, and ``decks`` into a 12-column chronologically sorted table
      containing strictly observable fields (no future-derived columns).
    - Atomic writes (``*.parquet.tmp`` -> ``os.replace``) so interrupted runs never corrupt cache.
    - Automatic resume: skips already-cached users unless ``overwrite=True``.
    """

    def __init__(self, raw_dir: Path | str, processed_dir: Path | str) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)

    def user_cache_path(self, user_id: int) -> Path:
        return self.processed_dir / f"user_{user_id}.parquet"

    def stats_path(self) -> Path:
        return self.processed_dir / "user_stats.parquet"

    def is_cached(self, user_id: int) -> bool:
        return self.user_cache_path(user_id).exists()

    def discover_user_ids(self) -> list[int]:
        rev_root = self.raw_dir / "revlogs"
        if not rev_root.exists():
            return []
        ids: list[int] = []
        for p in rev_root.iterdir():
            if p.is_dir() and p.name.startswith("user_id="):
                try:
                    ids.append(int(p.name.split("=", 1)[1]))
                except ValueError:
                    continue
        ids.sort()
        return ids

    def build_user_frame(self, user_id: int) -> pd.DataFrame:
        """Load raw revlogs/cards/decks for one user and return the cleaned 12-column DataFrame."""
        rev = _read_raw_partition(self.raw_dir, "revlogs", user_id)
        if rev is None:
            raise FileNotFoundError(f"Raw revlogs not found for user_id={user_id} under {self.raw_dir}")

        rev = rev[rev["rating"].isin([1, 2, 3, 4])].copy()
        if rev.empty:
            return pd.DataFrame({c: pd.Series(dtype="int64") for c in PROCESSED_COLUMNS})

        cards = _read_raw_partition(self.raw_dir, "cards", user_id)
        decks = _read_raw_partition(self.raw_dir, "decks", user_id)

        if cards is not None and not cards.empty:
            cards = cards.drop_duplicates(subset=["card_id"], keep="last")
            rev = rev.merge(cards[["card_id", "note_id", "deck_id"]], on="card_id", how="left")
        else:
            rev["note_id"] = -1
            rev["deck_id"] = -1

        if decks is not None and not decks.empty:
            decks = decks.drop_duplicates(subset=["deck_id"], keep="last")
            rev = rev.merge(decks[["deck_id", "parent_id", "preset_id"]], on="deck_id", how="left")
        else:
            rev["parent_id"] = -1
            rev["preset_id"] = -1

        if "review_time" not in rev.columns:
            rev["review_time"] = np.arange(len(rev), dtype=np.int64)

        rev = rev.sort_values("review_time", kind="mergesort").reset_index(drop=True)

        for col in ("card_id", "note_id", "deck_id", "parent_id", "preset_id", "review_time", "elapsed_seconds"):
            rev[col] = rev[col].fillna(-1).astype(np.int64)
        for col in ("day_offset", "elapsed_days", "duration"):
            rev[col] = rev[col].fillna(-1).astype(np.int32)
        for col in ("rating", "state"):
            rev[col] = rev[col].fillna(-1).astype(np.int8)

        return rev[list(PROCESSED_COLUMNS)]

    def process_user(self, user_id: int, *, overwrite: bool = False) -> UserProcessSummary:
        """Process and atomically cache one user; returns immediately if already cached."""
        out_path = self.user_cache_path(user_id)
        if out_path.exists() and not overwrite:
            return UserProcessSummary(user_id=user_id, status="cached")

        df = self.build_user_frame(user_id)
        if df.empty:
            return UserProcessSummary(user_id=user_id, status="empty")

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, out_path)

        span_days = int(df["day_offset"].max() - df["day_offset"].min())
        pass_rate = float((df["rating"] > 1).mean())
        return UserProcessSummary(
            user_id=user_id,
            status="done",
            n_reviews=len(df),
            span_days=span_days,
            pass_rate=pass_rate,
        )

    def load_user_frame(self, user_id: int, *, auto_cache: bool = True) -> pd.DataFrame:
        """Load cleaned 12-column DataFrame for one user, using cache if present."""
        cache_path = self.user_cache_path(user_id)
        if cache_path.exists():
            return pd.read_parquet(cache_path)
        if auto_cache:
            self.process_user(user_id, overwrite=False)
            if cache_path.exists():
                return pd.read_parquet(cache_path)
        return self.build_user_frame(user_id)

    def build_stats_table(self, user_ids: list[int] | None = None) -> pd.DataFrame:
        """Summarize all currently cached users into user_stats.parquet for split selection."""
        if user_ids is None:
            files = sorted(self.processed_dir.glob("user_*.parquet"))
        else:
            files = [self.user_cache_path(u) for u in user_ids if self.is_cached(u)]

        rows: list[dict[str, Any]] = []
        for f in files:
            stem = f.stem
            if not stem.startswith("user_") or stem == "user_stats":
                continue
            uid = int(stem.split("_", 1)[1])
            df = pd.read_parquet(f, columns=["day_offset", "rating", "elapsed_days"])
            n_rev = len(df)
            span = int(df["day_offset"].max() - df["day_offset"].min()) if n_rev > 0 else 0
            n_day_eval = int((df["elapsed_days"] >= 1).sum())
            pass_rate = float((df["rating"] > 1).mean()) if n_rev > 0 else float("nan")
            rows.append({
                "user_id": uid,
                "n_reviews": n_rev,
                "n_day_reviews": n_day_eval,
                "span_days": span,
                "pass_rate": pass_rate,
            })

        stats_df = pd.DataFrame(rows).sort_values("user_id").reset_index(drop=True)
        if not stats_df.empty:
            self.processed_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_path().with_suffix(".parquet.tmp")
            stats_df.to_parquet(tmp, index=False)
            os.replace(tmp, self.stats_path())
        return stats_df

    def process_all(
        self,
        user_ids: list[int] | None = None,
        *,
        workers: int = 8,
        overwrite: bool = False,
        update_stats: bool = True,
    ) -> dict[str, int]:
        """Batch-process users in parallel with automatic resume on interruption."""
        uids = self.discover_user_ids() if user_ids is None else list(user_ids)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        done_cnt = 0
        cached_cnt = 0
        empty_cnt = 0

        if workers <= 1:
            for uid in tqdm(uids, desc="Preparing users"):
                s = self.process_user(uid, overwrite=overwrite)
                if s.status == "done":
                    done_cnt += 1
                elif s.status == "cached":
                    cached_cnt += 1
                else:
                    empty_cnt += 1
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(_process_one_worker, self.raw_dir, self.processed_dir, uid, overwrite)
                    for uid in uids
                ]
                for fut in tqdm(as_completed(futs), total=len(futs), desc="Preparing users"):
                    s = fut.result()
                    if s.status == "done":
                        done_cnt += 1
                    elif s.status == "cached":
                        cached_cnt += 1
                    else:
                        empty_cnt += 1

        if update_stats and (done_cnt > 0 or not self.stats_path().exists()):
            self.build_stats_table(uids)

        return {
            "total": len(uids),
            "done": done_cnt,
            "cached": cached_cnt,
            "empty": empty_cnt,
        }


def load_user_data(
    data_dir: Path,
    user_id: int,
    *,
    processed_dir: Path | None = None,
    auto_cache: bool = True,
) -> UserData:
    """Load one user's 12-column sorted review table via UserDataPreprocessor."""
    p_dir = processed_dir if processed_dir is not None else (data_dir.parent / "processed")
    prep = UserDataPreprocessor(raw_dir=data_dir, processed_dir=p_dir)
    df = prep.load_user_frame(user_id, auto_cache=auto_cache)
    return UserData(user_id=user_id, revlogs=df)
