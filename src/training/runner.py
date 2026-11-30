from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmark.data import load_user_data
from training.base import TrainingRunConfig, TrainingSpec
from training.litdata_cache import compact_user_collate, ensure_litdata_cache
from training.registry import get_training_spec

SECONDS_PER_DAY = 86400.0


def _git_commit_or_unknown() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _compute_normalization_stats(
    cfg: TrainingRunConfig,
    *,
    use_duration: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute population mean and std of log(1e-5 + delay) [and log(clamped duration)] on train users."""
    count = 0
    dim = 2 if use_duration else 1
    mean = np.zeros(dim, dtype=np.float64)
    m2 = np.zeros(dim, dtype=np.float64)

    for uid in cfg.train_user_ids:
        df = load_user_data(cfg.data_dir, uid, processed_dir=cfg.processed_dir).revlogs
        es = df["elapsed_seconds"].to_numpy(dtype=np.float64)
        delay = np.maximum(es, 0.0) / SECONDS_PER_DAY
        x_delay = np.log(1e-5 + delay)
        if use_duration:
            dur = df["duration"].to_numpy(dtype=np.float64) if "duration" in df.columns else np.full_like(delay, 100.0)
            x_dur = np.log(np.clip(dur, 100.0, 60000.0))
            feats = np.column_stack((x_delay, x_dur))
        else:
            feats = x_delay[:, None]

        n_b = len(feats)
        if n_b == 0:
            continue
        mean_b = feats.mean(axis=0)
        m2_b = ((feats - mean_b) ** 2).sum(axis=0)
        delta = mean_b - mean
        new_count = count + n_b
        mean = mean + delta * (n_b / new_count)
        m2 = m2 + m2_b + (delta**2) * (count * n_b / new_count)
        count = new_count

    if count <= 1:
        return torch.zeros(dim, dtype=torch.float32), torch.ones(dim, dtype=torch.float32)
    std = np.sqrt(np.maximum(m2 / count, 1e-12)).clip(min=1e-6)
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


def _build_streaming_loader(
    cache_dir: Path,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    collate_fn: Any,
) -> Any:
    import litdata as ld

    ds = ld.StreamingDataset(input_dir=str(cache_dir), shuffle=shuffle)
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
    }
    if num_workers > 0:
        # LitData prefers spawn over fork on Linux to avoid subtle lock/state bugs
        kwargs["multiprocessing_context"] = "spawn"
    return ld.StreamingDataLoader(ds, **kwargs)


def run_training(cfg: TrainingRunConfig, *, resume: bool = True) -> Path:
    """Unified training entry point: processed data -> LitData cache -> Lightning -> weights + meta."""
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    if cfg.devices != 1:
        raise ValueError(f"Training currently supports single-device execution (devices=1) only, got {cfg.devices!r}.")
    if cfg.precision not in {"32-true", "16-mixed", "bf16-mixed"}:
        raise ValueError(
            f"Unsupported precision {cfg.precision!r}; use one of '32-true', '16-mixed', or 'bf16-mixed'."
        )
    if not set(cfg.train_user_ids).isdisjoint(cfg.val_user_ids):
        overlap = sorted(set(cfg.train_user_ids) & set(cfg.val_user_ids))[:10]
        raise ValueError(f"train_user_ids and val_user_ids must be disjoint; overlap sample: {overlap}")

    spec: TrainingSpec = get_training_spec(cfg.algo_name)
    for locked_key in spec.locked_hyperparams:
        if locked_key in cfg.hyperparams and cfg.hyperparams[locked_key] != spec.hyperparams.get(locked_key):
            raise ValueError(
                f"Config cannot override structural hyperparameter {locked_key!r} for {spec.name!r} "
                f"(expected {spec.hyperparams.get(locked_key)!r}, got {cfg.hyperparams[locked_key]!r})."
            )
    hp: dict[str, Any] = {**spec.hyperparams, **cfg.hyperparams}

    L.seed_everything(cfg.seed, workers=True)

    train_cache = ensure_litdata_cache(
        litdata_dir=cfg.litdata_dir,
        feature_schema=spec.feature_schema,
        mode=spec.mode,
        user_ids=cfg.train_user_ids,
        data_dir=cfg.data_dir,
        processed_dir=cfg.processed_dir,
        extractor=spec.extract_user,
        num_workers=cfg.num_workers,
    )
    val_cache = ensure_litdata_cache(
        litdata_dir=cfg.litdata_dir,
        feature_schema=spec.feature_schema,
        mode=spec.mode,
        user_ids=cfg.val_user_ids,
        data_dir=cfg.data_dir,
        processed_dir=cfg.processed_dir,
        extractor=spec.extract_user,
        num_workers=cfg.num_workers,
    )

    collate = spec.collate_fn or compact_user_collate
    loader_bs = int(hp.get("users_per_batch", 1))
    train_loader = _build_streaming_loader(
        train_cache,
        batch_size=loader_bs,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )
    val_loader = _build_streaming_loader(
        val_cache,
        batch_size=loader_bs,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate,
    )

    module = spec.build_module(hp)
    net = getattr(module, "net", module)
    if hasattr(net, "set_normalization_params"):
        mean, std = _compute_normalization_stats(cfg, use_duration=bool(hp.get("use_duration", False)))
        net.set_normalization_params(mean, std)

    run_dir = cfg.out_dir / (cfg.run_name or spec.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg.config_path is not None and cfg.config_path.exists():
        shutil.copy2(cfg.config_path, run_dir / f"config{cfg.config_path.suffix}")

    ckpt_cb = ModelCheckpoint(
        dirpath=str(run_dir / "checkpoints"),
        filename="epoch-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=-1,
        save_last=True,
    )
    logger = CSVLogger(save_dir=str(run_dir), name="logs")

    max_epochs = int(hp.get("max_epochs", 10))
    trainer = L.Trainer(
        default_root_dir=str(run_dir),
        max_epochs=max_epochs,
        accelerator=cfg.accelerator,
        devices=cfg.devices,
        precision=cfg.precision,  # type: ignore[arg-type]
        inference_mode=False,
        callbacks=[ckpt_cb],
        logger=logger,
        log_every_n_steps=int(hp.get("log_every_n_steps", 10)),
    )
    last_ckpt = run_dir / "checkpoints" / "last.ckpt"
    fp_path = run_dir / "run_fingerprint.json"
    current_fp = {
        "algo_name": spec.name,
        "family": spec.family,
        "feature_schema": spec.feature_schema,
        "mode": spec.mode,
        "hyperparams": hp,
        "train_user_ids": list(cfg.train_user_ids),
        "val_user_ids": list(cfg.val_user_ids),
    }
    resume_ckpt: str | None = None
    if resume and last_ckpt.exists():
        if fp_path.exists():
            saved_fp = json.loads(fp_path.read_text(encoding="utf-8"))
            if saved_fp != current_fp:
                raise RuntimeError(
                    f"Existing checkpoint {last_ckpt} does not match current training config/splits. "
                    "Pass --no-resume to start fresh or choose a new run_name."
                )
        resume_ckpt = str(last_ckpt)
    fp_path.write_text(json.dumps(current_fp, indent=2, sort_keys=True), encoding="utf-8")
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=resume_ckpt)

    weights_path = run_dir / "weights.pt"
    if trainer.is_global_zero:
        export_module = module
        if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists():
            ckpt_data = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
            export_module.load_state_dict(ckpt_data["state_dict"], strict=True)
            if hasattr(export_module, "on_load_checkpoint"):
                export_module.on_load_checkpoint(ckpt_data)

        export_net = getattr(export_module, "net", export_module)
        torch.save(export_net.state_dict(), weights_path)

        inner_opt_state = getattr(export_module, "inner_opt_state", None)
        opt_weights_path = run_dir / "opt_weights.pt"
        if inner_opt_state is not None:
            torch.save(inner_opt_state, opt_weights_path)
        else:
            opt_weights_path.unlink(missing_ok=True)

        meta = {
            "algo_name": spec.name,
            "family": spec.family,
            "feature_schema": spec.feature_schema,
            "mode": spec.mode,
            "hyperparams": hp,
            "train_user_ids": list(cfg.train_user_ids),
            "val_user_ids": list(cfg.val_user_ids),
            "best_model_path": ckpt_cb.best_model_path,
            "best_val_loss": float(ckpt_cb.best_model_score.item()) if ckpt_cb.best_model_score is not None else None,
            "git_commit": _git_commit_or_unknown(),
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return weights_path
