from __future__ import annotations

import copy
import math
from typing import Any

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from algorithm.lstm.model import LSTMNet
from benchmark.config import Mode
from benchmark.data import UserData
from training.base import TrainingSpec
from training.litdata_cache import gather_compact_slice
from training.registry import register_trainer

SECONDS_PER_DAY = 86400.0


def extract_lstm_user(user: UserData, mode: Mode, max_seq_len: int = 64) -> dict[str, np.ndarray]:
    """Compact flat event array for LSTM (short+secs+duration; equalizes target selection to day when mode=='day')."""
    frame = user.revlogs
    ed = frame["elapsed_days"].to_numpy(dtype=np.float64)
    es = frame["elapsed_seconds"].to_numpy(dtype=np.float64)
    ratings = frame["rating"].to_numpy(dtype=np.float32)
    durations = (
        frame["duration"].to_numpy(dtype=np.float32)
        if "duration" in frame.columns
        else np.zeros(len(frame), dtype=np.float32)
    )
    cids = frame["card_id"].to_numpy()

    order = np.argsort(cids, kind="stable")
    positions = np.empty_like(order)
    positions[order] = np.arange(len(order))
    counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)

    retained = np.arange(len(frame) + 1, dtype=np.int64)
    ends_all = retained[positions]
    raw_lengths = ends_all - retained[positions - counts]

    elapsed = (np.maximum(es, 0.0) / SECONDS_PER_DAY).astype(np.float32)
    valid = (ed > 0.0) if mode == "day" else (es > 0.0)
    eligible = np.flatnonzero((counts > 0) & (raw_lengths > 0) & valid)

    step_dt = np.where(counts[order] == 0, 0.0, elapsed[order]).astype(np.float32)
    events = np.column_stack((step_dt, durations[order], ratings[order])).astype(np.float32)
    return {
        "events": events,
        "ends": ends_all[eligible].astype(np.int64),
        "lengths": raw_lengths[eligible].clip(max=max_seq_len).astype(np.int64),
        "delta_t": elapsed[eligible].astype(np.float32),
        "y": (ratings[eligible] > 1.0).astype(np.float32),
    }


class LSTMReptileModule(L.LightningModule):
    """Self-contained Reptile LightningModule for LSTMNet with checkpoint-synced inner_opt_state."""

    def __init__(self, hyperparams: dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters(hyperparams)
        self.automatic_optimization = False
        self.net = LSTMNet(use_duration=True)
        self.inner_lr = float(hyperparams.get("inner_lr", 2.5e-3))
        self.inner_steps = int(hyperparams.get("inner_steps", 8))
        self.inner_batch_size = int(hyperparams.get("inner_batch_size", 16384))
        self.outer_lr = float(hyperparams.get("outer_lr", 3e-3))
        self.init_reg = float(hyperparams.get("init_reg", 1e-4))
        self.grad_clip = float(hyperparams.get("grad_clip", 1.0))
        self.sub_batch_size = int(hyperparams.get("sub_batch_size", 4096))
        self.max_epochs = int(hyperparams.get("max_epochs", 100))
        self.inner_opt_state: dict[str, Any] | None = None

    def on_fit_start(self) -> None:
        if self.trainer is not None and self.trainer.world_size > 1:
            raise RuntimeError("Reptile training only supports single-device execution (world_size=1).")

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["inner_opt_state"] = copy.deepcopy(self.inner_opt_state)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self.inner_opt_state = copy.deepcopy(checkpoint.get("inner_opt_state"))

    def _inner_adapt(
        self, sample: dict[str, Tensor], pool: Tensor, *, update_opt_state: bool
    ) -> tuple[LSTMNet, float]:
        adapted = copy.deepcopy(self.net)
        adapted.train()
        init_params = [p.detach().clone() for p in self.net.parameters()]
        inner_opt = torch.optim.AdamW(adapted.parameters(), lr=self.inner_lr)
        if self.inner_opt_state is not None:
            inner_opt.load_state_dict(copy.deepcopy(self.inner_opt_state))
            for pg in inner_opt.param_groups:
                pg["lr"] = self.inner_lr

        n_pool = int(pool.numel())
        last_loss = 0.0
        for _ in range(self.inner_steps):
            if n_pool > self.inner_batch_size:
                step_idx = pool[torch.randperm(n_pool, device=pool.device)[: self.inner_batch_size]]
            else:
                step_idx = pool
            inner_opt.zero_grad(set_to_none=True)
            n_step = int(step_idx.numel())
            loss_sum = 0.0
            for start in range(0, n_step, self.sub_batch_size):
                sub_idx = step_idx[start : start + self.sub_batch_size]
                seqs, dt, lens, y = gather_compact_slice(sample, sub_idx, self.device)
                p = adapted.batch_process(seqs, dt, lens)["retentions"].clamp(1e-6, 1.0 - 1e-6)
                chunk_sum = F.binary_cross_entropy(p, y, reduction="sum")
                (chunk_sum / float(n_step)).backward()
                loss_sum += float(chunk_sum.detach().item())
            if self.init_reg > 0.0:
                reg = sum(((p - p0) ** 2).sum() for p, p0 in zip(adapted.parameters(), init_params, strict=True))
                (self.init_reg * reg).backward()
            if self.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(adapted.parameters(), self.grad_clip)
            inner_opt.step()
            last_loss = loss_sum / float(n_step)

        if update_opt_state:
            self.inner_opt_state = copy.deepcopy(inner_opt.state_dict())
        return adapted, last_loss

    def training_step(self, batch: list[dict[str, Tensor]], batch_idx: int) -> None:
        if len(batch) != 1:
            raise ValueError(f"Reptile requires users_per_batch=1, got {len(batch)}")
        sample = batch[0]
        n = int(sample["lengths"].numel())
        if n == 0:
            return

        pool = torch.arange(n, device=sample["lengths"].device)
        adapted, last_loss = self._inner_adapt(sample, pool, update_opt_state=True)

        outer_opt = self.optimizers()
        assert isinstance(outer_opt, torch.optim.Optimizer)
        outer_opt.zero_grad(set_to_none=True)
        for p_meta, p_adapt in zip(self.net.parameters(), adapted.parameters(), strict=True):
            p_meta.grad = (p_meta.data - p_adapt.data).clone()
        outer_opt.step()

        sch = self.lr_schedulers()
        if sch is not None and not isinstance(sch, list):
            sch.step()
        self.log("train_loss", last_loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=n)

    def validation_step(self, batch: list[dict[str, Tensor]], batch_idx: int) -> None:
        if len(batch) != 1:
            raise ValueError(f"Reptile requires users_per_batch=1, got {len(batch)}")
        sample = batch[0]
        n = int(sample["lengths"].numel())
        if n < 2:
            return

        split = n // 2
        prefix = torch.arange(0, split, device=sample["lengths"].device)
        suffix = torch.arange(split, n, device=sample["lengths"].device)
        with torch.inference_mode(False), torch.enable_grad():
            adapted, _ = self._inner_adapt(sample, prefix, update_opt_state=False)
        adapted.eval()
        loss_sum = 0.0
        with torch.no_grad():
            for start in range(0, len(suffix), self.sub_batch_size):
                sub_idx = suffix[start : start + self.sub_batch_size]
                seqs, dt, lens, y = gather_compact_slice(sample, sub_idx, self.device)
                p = adapted.batch_process(seqs, dt, lens)["retentions"].clamp(1e-6, 1.0 - 1e-6)
                loss_sum += float(F.binary_cross_entropy(p, y, reduction="sum").item())
        self.log("val_loss", loss_sum / float(len(suffix)), prog_bar=True, on_step=False, on_epoch=True, batch_size=len(suffix))

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list[dict[str, Any]]]:
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.outer_lr)
        total_steps = max(1, int(self.trainer.estimated_stepping_batches)) if self.trainer is not None else max(1, self.max_epochs * 100)
        warmup = max(1, total_steps // 10)

        def _lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            progress = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        return [opt], [{"scheduler": sched, "interval": "step"}]


for _mode in ("day", "sec"):
    register_trainer(
        TrainingSpec(
            name=f"lstm_{_mode}",
            family="lstm",
            feature_schema=f"lstm_{_mode}",
            mode=_mode,
            hyperparams={
                "mode": _mode,
                "use_duration": True,
                "users_per_batch": 1,
                "inner_lr": 2.5e-3,
                "inner_steps": 8,
                "inner_batch_size": 16384,
                "outer_lr": 3e-3,
                "init_reg": 1e-4,
                "grad_clip": 1.0,
                "max_epochs": 100,
                "sub_batch_size": 4096,
            },
            extract_user=extract_lstm_user,
            build_module=LSTMReptileModule,
            locked_hyperparams=("mode", "use_duration", "users_per_batch"),
        )
    )
