from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from benchmark.config import Mode
from benchmark.data import UserData

if TYPE_CHECKING:
    import lightning as L

UserExtractor = Callable[[UserData, Mode], dict[str, np.ndarray]]
ModuleBuilder = Callable[[dict[str, Any]], "L.LightningModule"]
CollateFn = Callable[[list[dict[str, Any]]], list[dict[str, torch.Tensor]]]


@dataclass(frozen=True)
class TrainingSpec:
    """Declarative specification for a trainable model variant."""

    name: str
    family: str
    feature_schema: str
    mode: Mode
    hyperparams: dict[str, Any]
    extract_user: UserExtractor
    build_module: ModuleBuilder
    collate_fn: CollateFn | None = None
    locked_hyperparams: tuple[str, ...] = ("mode", "use_duration")


@dataclass(frozen=True)
class TrainingRunConfig:
    """Unified, auditable input contract for `run_training` (loaded from TOML)."""

    algo_name: str
    processed_dir: Path
    train_user_ids: tuple[int, ...]
    val_user_ids: tuple[int, ...]
    out_dir: Path
    run_name: str | None = None
    config_path: Path | None = None
    litdata_dir: Path = Path("data/litdata")
    data_dir: Path = Path("data/anki-revlogs-10k-id")
    accelerator: str = "auto"
    devices: int | str = 1
    precision: str = "32-true"
    num_workers: int = 4
    seed: int = 42
    hyperparams: dict[str, Any] = field(default_factory=dict)
