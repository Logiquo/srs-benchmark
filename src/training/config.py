from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from training.base import TrainingRunConfig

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


def load_training_config(config_path: Path) -> TrainingRunConfig:
    """Load an auditable TrainingRunConfig from a committed .toml file."""
    data: dict[str, Any] = tomllib.loads(config_path.read_text(encoding="utf-8"))
    paths = data.get("paths", {})
    trainer = data.get("trainer", {})
    hyperparams = data.get("hyperparams", {})

    algo_name = str(data["algo"])
    default_run_name = f"{config_path.parent.name}_{config_path.stem}"
    run_name = str(data.get("run_name", default_run_name))
    train_split = _resolve_path(paths["train_split"])
    val_split = _resolve_path(paths["val_split"])

    devices_raw = trainer.get("devices", 1)
    devices: int | str = int(devices_raw) if isinstance(devices_raw, int) else str(devices_raw)

    return TrainingRunConfig(
        algo_name=algo_name,
        run_name=run_name,
        config_path=config_path,
        processed_dir=_resolve_path(paths.get("processed_dir", "data/processed")),
        data_dir=_resolve_path(paths.get("data_dir", "data/anki-revlogs-10k-id")),
        litdata_dir=_resolve_path(paths.get("litdata_dir", "data/litdata")),
        out_dir=_resolve_path(paths.get("out_dir", "artifacts/trained")),
        train_user_ids=_load_split_ids(train_split),
        val_user_ids=_load_split_ids(val_split),
        accelerator=str(trainer.get("accelerator", "auto")),
        devices=devices,
        precision=str(trainer.get("precision", "32-true")),
        num_workers=int(trainer.get("num_workers", 4)),
        seed=int(trainer.get("seed", 42)),
        hyperparams=dict(hyperparams),
    )
