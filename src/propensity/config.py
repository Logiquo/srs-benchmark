from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from propensity.base import PropensityRunConfig

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def _load_split_ids(path: Path) -> tuple[int, ...]:
    ids: list[int] = []
    seen: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            uid = int(s)
            if uid not in seen:
                seen.add(uid)
                ids.append(uid)
    return tuple(ids)


def load_propensity_config(config_path: Path | str) -> PropensityRunConfig:
    """Load an auditable PropensityRunConfig from a committed .toml file."""
    cfg_path = Path(config_path)
    data: dict[str, Any] = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    paths = data.get("paths", {})
    trainer = data.get("trainer", {})
    hyperparams = data.get("hyperparams", {})

    model_name = str(data["model"])
    run_name = str(data.get("run_name", cfg_path.stem))
    train_split = _resolve_path(paths["train_split"])
    val_split = _resolve_path(paths["val_split"])
    eval_split = _resolve_path(paths.get("eval_split", "configs/splits/eval.txt"))

    return PropensityRunConfig(
        model_name=model_name,
        run_name=run_name,
        config_path=cfg_path,
        data_dir=_resolve_path(paths.get("data_dir", "data/anki-revlogs-10k-id")),
        processed_dir=_resolve_path(paths.get("processed_dir", "data/processed")),
        out_dir=_resolve_path(paths.get("out_dir", "artifacts/propensity")),
        train_user_ids=_load_split_ids(train_split),
        val_user_ids=_load_split_ids(val_split),
        eval_user_ids=_load_split_ids(eval_split),
        device=str(trainer.get("device", "auto")),
        num_workers=int(trainer.get("num_workers", 8)),
        seed=int(trainer.get("seed", 42)),
        max_interval_days=int(trainer.get("max_interval_days", 3650)),
        hyperparams=dict(hyperparams),
    )
