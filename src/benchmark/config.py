from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Mode = Literal["day", "sec"]


@dataclass(frozen=True)
class BenchmarkConfig:
    data_dir: Path = Path("data/anki-revlogs-10k-id")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    splits_dir: Path = Path("configs/splits")

    target_drs: tuple[int, ...] = (70, 80, 85, 88, 90, 92, 94, 96)
    primary_dr: int = 90
    follow_up_days: int = 180
    max_interval_days: int = 3650
    stages: dict[str, tuple[int, int | None]] = field(
        default_factory=lambda: {
            "all": (0, None),
            "early": (0, 500),
            "mid": (500, 5000),
            "late": (5000, None),
        }
    )

    workers: int = 8
    device: str = "cpu"
    overwrite: bool = False

    bootstrap_samples: int = 1000
    confidence_level: float = 0.95
    seed: int = 42

    def predictions_dir(self, mode: Mode, split: str, algo: str) -> Path:
        return self.artifacts_dir / "predictions" / mode / split / algo

    def results_dir(self, mode: Mode, split: str) -> Path:
        return self.artifacts_dir / "results" / mode / split

    def plots_dir(self, mode: Mode, split: str) -> Path:
        return self.artifacts_dir / "plots" / mode / split

    def load_user_ids(self, split: str) -> list[int]:
        path = self.splits_dir / f"{split}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Split file not found: {path}")
        ids: list[int] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                ids.append(int(line))
        return ids


def load_config(path: str | Path = "configs/benchmark.toml") -> BenchmarkConfig:
    cfg_path = Path(path)
    with cfg_path.open("rb") as f:
        raw = tomllib.load(f)

    paths = raw.get("paths", {})
    ev = raw.get("evaluation", {})
    runner = raw.get("runner", {})
    stats = raw.get("stats", {})

    raw_stages = ev.get("stages", {"all": [0, -1]})
    stages: dict[str, tuple[int, int | None]] = {}
    for name, bounds in raw_stages.items():
        lo, hi = int(bounds[0]), int(bounds[1])
        stages[name] = (lo, None if hi < 0 else hi)

    return BenchmarkConfig(
        data_dir=Path(paths.get("data_dir", "data/anki-revlogs-10k-id")),
        processed_dir=Path(paths.get("processed_dir", "data/processed")),
        artifacts_dir=Path(paths.get("artifacts_dir", "artifacts")),
        splits_dir=Path(paths.get("splits_dir", "configs/splits")),
        target_drs=tuple(int(d) for d in ev.get("target_drs", [70, 80, 85, 88, 90, 92, 94, 96])),
        primary_dr=int(ev.get("primary_dr", 90)),
        follow_up_days=int(ev.get("follow_up_days", 180)),
        max_interval_days=int(ev.get("max_interval_days", 3650)),
        stages=stages,
        workers=int(runner.get("workers", 8)),
        device=str(runner.get("device", "cpu")),
        overwrite=bool(runner.get("overwrite", False)),
        bootstrap_samples=int(stats.get("bootstrap_samples", 1000)),
        confidence_level=float(stats.get("confidence_level", 0.95)),
        seed=int(stats.get("seed", 42)),
    )
