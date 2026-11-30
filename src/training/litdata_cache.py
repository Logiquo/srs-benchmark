from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from benchmark.config import Mode
from benchmark.data import load_user_data
from training.base import UserExtractor

SCHEMA_VERSION = "v3_compact"


def split_fingerprint(
    user_ids: Sequence[int],
    *,
    mode: Mode,
    processed_dir: Path | None = None,
    data_dir: Path | None = None,
) -> str:
    """Deterministic hash of deduplicated user IDs, mode, schema version, and input mtimes."""
    unique_ids = sorted(set(user_ids))
    parts = [SCHEMA_VERSION, mode]
    if data_dir is not None:
        parts.append(str(data_dir.resolve()))
    if processed_dir is not None:
        parts.append(str(processed_dir.resolve()))
        for uid in unique_ids:
            p = processed_dir / f"user_{uid}.parquet"
            mtime_ns = p.stat().st_mtime_ns if p.exists() else 0
            parts.append(f"{uid}:{mtime_ns}")
    else:
        parts.extend(str(uid) for uid in unique_ids)
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def cache_path_for(
    litdata_dir: Path,
    feature_schema: str,
    user_ids: Sequence[int],
    *,
    mode: Mode,
    processed_dir: Path | None = None,
    data_dir: Path | None = None,
) -> Path:
    fp = split_fingerprint(user_ids, mode=mode, processed_dir=processed_dir, data_dir=data_dir)
    return litdata_dir / f"{feature_schema}__{mode}__{SCHEMA_VERSION}__{fp}"


def _extract_worker(
    uid: int,
    *,
    data_dir: Path,
    processed_dir: Path,
    mode: Mode,
    extractor: UserExtractor,
) -> dict[str, np.ndarray]:
    user = load_user_data(data_dir, uid, processed_dir=processed_dir)
    sample = extractor(user, mode)
    sample["user_id"] = np.asarray([uid], dtype=np.int64)
    return sample


def _cache_is_complete(out_dir: Path, expected_items: int) -> bool:
    idx_path = out_dir / "index.json"
    if not idx_path.exists():
        return False
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        total = sum(int(c.get("chunk_size", 0)) for c in idx.get("chunks", []))
        return total == expected_items
    except (OSError, ValueError, TypeError):
        return False


def ensure_litdata_cache(
    *,
    litdata_dir: Path,
    feature_schema: str,
    mode: Mode,
    user_ids: Sequence[int],
    data_dir: Path,
    processed_dir: Path,
    extractor: UserExtractor,
    num_workers: int = 4,
    chunk_bytes: str = "64MB",
) -> Path:
    """Convert processed per-user parquets into a compact cached LitData dataset if missing or incomplete."""
    unique_ids = list(dict.fromkeys(user_ids))
    # Materialize any missing processed parquets before fingerprinting so a cold
    # processed_dir produces the same mtime-based fingerprint on runs #1 and #2.
    for uid in unique_ids:
        if not (processed_dir / f"user_{uid}.parquet").exists():
            load_user_data(data_dir, uid, processed_dir=processed_dir)
    out_dir = cache_path_for(
        litdata_dir,
        feature_schema,
        unique_ids,
        mode=mode,
        processed_dir=processed_dir,
        data_dir=data_dir,
    )
    if _cache_is_complete(out_dir, len(unique_ids)):
        return out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)

    import litdata as ld

    out_dir.mkdir(parents=True, exist_ok=True)
    fn = partial(
        _extract_worker,
        data_dir=data_dir,
        processed_dir=processed_dir,
        mode=mode,
        extractor=extractor,
    )
    ld.optimize(
        fn=fn,
        inputs=unique_ids,
        output_dir=str(out_dir),
        num_workers=max(1, min(num_workers, len(unique_ids))),
        chunk_bytes=chunk_bytes,
    )
    if not _cache_is_complete(out_dir, len(unique_ids)):
        raise RuntimeError(f"LitData cache at {out_dir} is incomplete (expected {len(unique_ids)} items).")
    meta = {
        "schema_version": SCHEMA_VERSION,
        "feature_schema": feature_schema,
        "mode": mode,
        "n_users": len(unique_ids),
        "user_ids": unique_ids,
    }
    (out_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def to_tensor_sample(raw: dict[str, Any]) -> dict[str, Tensor]:
    """Convert a LitData item (numpy arrays / tensors) into a dict of CPU PyTorch tensors."""
    out: dict[str, Tensor] = {}
    for k, v in raw.items():
        if isinstance(v, torch.Tensor):
            out[k] = v
        elif isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(np.ascontiguousarray(v))
        else:
            out[k] = torch.as_tensor(v)
    return out


def compact_user_collate(batch: list[dict[str, Any]]) -> list[dict[str, Tensor]]:
    """Preserve per-user boundaries without allocating dense `[N, 64, F]` padded tensors."""
    return [to_tensor_sample(item) for item in batch]


def gather_compact_slice(
    sample: dict[str, Tensor],
    indices: Tensor,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Gather `[L_max, len(indices), F]` on-the-fly for a small minibatch (memory < few MB)."""
    events = sample["events"]
    ends = sample["ends"][indices]
    lens = sample["lengths"][indices].long()
    max_l = int(lens.max().item())
    offsets = torch.arange(max_l, device=lens.device).unsqueeze(1)  # [L, 1]
    starts = ends - lens  # [B]
    gather_idx = starts.unsqueeze(0) + torch.minimum(offsets, lens.unsqueeze(0) - 1)  # [L, B]
    seqs = events[gather_idx]  # [L, B, F]
    seqs = seqs.masked_fill((offsets >= lens.unsqueeze(0)).unsqueeze(-1), 0.0)
    return (
        seqs.to(device=device, dtype=torch.float32),
        sample["delta_t"][indices].to(device=device, dtype=torch.float32),
        lens.to(device=device),
        sample["y"][indices].to(device=device, dtype=torch.float32),
    )
