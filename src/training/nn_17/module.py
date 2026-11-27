from __future__ import annotations

from typing import Any

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from algorithm.nn_17.model import NN17Net
from benchmark.config import Mode
from benchmark.data import UserData
from training.base import TrainingSpec
from training.litdata_cache import gather_compact_slice
from training.registry import register_trainer

SECONDS_PER_DAY = 86400.0


def extract_nn17_user(user: UserData, mode: Mode, max_seq_len: int = 64) -> dict[str, np.ndarray]:
    """Compact flat event array for NN-17 (~30x smaller than dense [N, 64, 3])."""
    frame = user.revlogs
    use_sec = mode == "sec"
    ed = frame["elapsed_days"].to_numpy(dtype=np.float64)
    es = frame["elapsed_seconds"].to_numpy(dtype=np.float64)
    ratings = frame["rating"].to_numpy(dtype=np.float32)
    cids = frame["card_id"].to_numpy()

    order = np.argsort(cids, kind="stable")
    positions = np.empty_like(order)
    positions[order] = np.arange(len(order))
    counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)

    keep = np.ones(len(frame), dtype=bool) if use_sec else ((ed > 0.0) | (counts == 0))
    retained = np.concatenate(([0], keep[order].cumsum()))
    ends_all = retained[positions]
    raw_lengths = ends_all - retained[positions - counts]

    elapsed = (np.maximum(es, 0.0) / SECONDS_PER_DAY if use_sec else np.maximum(ed, 0.0)).astype(np.float32)
    valid = (es > 0.0) if use_sec else (ed > 0.0)
    eligible = np.flatnonzero((counts > 0) & (raw_lengths > 0) & valid)

    hist_idx = order[keep[order]]
    step_dt = np.where(counts[hist_idx] == 0, 0.0, elapsed[hist_idx]).astype(np.float32)
    card_sorted = cids[hist_idx]
    is_lapse = (ratings[hist_idx] == 1.0).astype(np.float32)
    lapses = np.zeros(len(hist_idx), dtype=np.float32)
    for i in range(1, len(hist_idx)):
        if card_sorted[i] == card_sorted[i - 1]:
            lapses[i] = lapses[i - 1] + is_lapse[i - 1]
    events = np.column_stack((step_dt, ratings[hist_idx], lapses)).astype(np.float32)
    return {
        "events": events,
        "ends": ends_all[eligible].astype(np.int64),
        "lengths": raw_lengths[eligible].clip(max=max_seq_len).astype(np.int64),
        "delta_t": elapsed[eligible].astype(np.float32),
        "y": (ratings[eligible] > 1.0).astype(np.float32),
    }


class NN17LightningModule(L.LightningModule):
    """Self-contained Lightning trainer for NN17Net using compact LitData samples."""

    def __init__(self, hyperparams: dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters(hyperparams)
        self.automatic_optimization = False
        mode: Mode = hyperparams.get("mode", "day")
        self.net = NN17Net(mode=mode)
        self.lr = float(hyperparams.get("lr", 4e-2))
        self.weight_decay = float(hyperparams.get("weight_decay", 1e-4))
        self.grad_clip = float(hyperparams.get("grad_clip", 1.0))
        self.sub_batch_size = int(hyperparams.get("sub_batch_size", 4096))
        self.max_epochs = int(hyperparams.get("max_epochs", 32))

    def training_step(self, batch: list[dict[str, Tensor]], batch_idx: int) -> None:
        total_n = sum(int(u["lengths"].numel()) for u in batch)
        if total_n == 0:
            return

        opt = self.optimizers()
        assert isinstance(opt, torch.optim.Optimizer)
        opt.zero_grad(set_to_none=True)

        total_loss_val = 0.0
        for sample in batch:
            n_u = int(sample["lengths"].numel())
            if n_u == 0:
                continue
            for start in range(0, n_u, self.sub_batch_size):
                idx = torch.arange(start, min(start + self.sub_batch_size, n_u), device=sample["lengths"].device)
                seqs, dt, lens, y = gather_compact_slice(sample, idx, self.device)
                p = self.net.batch_process(seqs, dt, lens)["retentions"].clamp(1e-6, 1.0 - 1e-6)
                chunk_sum = F.binary_cross_entropy(p, y, reduction="sum")
                self.manual_backward(chunk_sum / float(total_n))
                total_loss_val += float(chunk_sum.detach().item())

        if self.grad_clip > 0.0:
            self.clip_gradients(opt, gradient_clip_val=self.grad_clip, gradient_clip_algorithm="norm")
        opt.step()
        self.net.clipper(self.net)

        sch = self.lr_schedulers()
        if sch is not None and not isinstance(sch, list):
            sch.step()

        self.log("train_loss", total_loss_val / float(total_n), prog_bar=True, on_step=False, on_epoch=True, batch_size=total_n)

    def validation_step(self, batch: list[dict[str, Tensor]], batch_idx: int) -> None:
        total_n = sum(int(u["lengths"].numel()) for u in batch)
        if total_n == 0:
            return

        total_loss_val = 0.0
        with torch.no_grad():
            for sample in batch:
                n_u = int(sample["lengths"].numel())
                for start in range(0, n_u, self.sub_batch_size):
                    idx = torch.arange(start, min(start + self.sub_batch_size, n_u), device=sample["lengths"].device)
                    seqs, dt, lens, y = gather_compact_slice(sample, idx, self.device)
                    p = self.net.batch_process(seqs, dt, lens)["retentions"].clamp(1e-6, 1.0 - 1e-6)
                    total_loss_val += float(F.binary_cross_entropy(p, y, reduction="sum").item())

        self.log("val_loss", total_loss_val / float(total_n), prog_bar=True, on_step=False, on_epoch=True, batch_size=total_n)

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list[dict[str, Any]]]:
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        t_max = max(1, int(self.trainer.estimated_stepping_batches)) if self.trainer is not None else max(1, self.max_epochs * 64)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max)
        return [opt], [{"scheduler": sched, "interval": "step"}]


for _mode in ("day", "sec"):
    register_trainer(
        TrainingSpec(
            name=f"nn_17_{_mode}",
            family="nn_17",
            feature_schema=f"nn_17_{_mode}",
            mode=_mode,
            hyperparams={
                "mode": _mode,
                "lr": 4e-2,
                "weight_decay": 1e-4,
                "grad_clip": 1.0,
                "max_epochs": 32,
                "users_per_batch": 8,
                "sub_batch_size": 4096,
            },
            extract_user=extract_nn17_user,
            build_module=NN17LightningModule,
        )
    )
