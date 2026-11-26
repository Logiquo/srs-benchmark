from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

REFIT_REVIEW_COUNTS: tuple[int, ...] = tuple(2**k for k in range(6, 25))
BATCH_SIZE = 512
N_EPOCHS = 5
LEARNING_RATE = 0.04
MAX_SEQ_LEN = 64
SECONDS_PER_DAY = 86400
MIN_INTERVAL, MAX_INTERVAL = 1 / SECONDS_PER_DAY, 36500.0


class ACTRModel(nn.Module):
    init_w = (0.176786766570677, 0.216967308403809, 0.254893976981164, -0.704205679427144, 0.025)

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(self.init_w, dtype=torch.float32))

    def _strength(self, age: Tensor, decay: Tensor) -> Tensor:
        return ((age * SECONDS_PER_DAY * self.w[4]).clamp_min(1)).pow(-decay)

    def activations(self, sp: Tensor) -> Tensor:
        """Compute activation at each presentation in a time-major batch."""
        activations = [torch.full_like(sp[0], -torch.inf, dtype=self.w.dtype)]
        for i in range(1, len(sp)):
            decay = self.w[1] * torch.stack(activations).exp() + self.w[0]
            strength = self._strength(sp[i] - sp[:i], decay)
            activations.append(strength.sum(dim=0).log().to(self.w.dtype))
        return torch.stack(activations)

    def recall(self, activation: Tensor) -> Tensor:
        return ((activation - self.w[3]) / self.w[2]).sigmoid()

    def forward(self, sp: Tensor) -> Tensor:
        return self.recall(self.activations(sp)[1:])

    @torch.no_grad()
    def clip_parameters(self) -> None:
        self.w[:3].clamp_(0.001, 1.0)
        self.w[3].clamp_max_(-0.001)
        self.w[4].clamp_(0.001, 1.0)

    @torch.no_grad()
    def intervals(
        self, ages: Tensor, activations: Tensor, past: Tensor, target_drs: list[int]
    ) -> Iterator[Tensor]:
        decay = self.w[1] * activations.exp() + self.w[0]
        min_log, max_log = math.log(MIN_INTERVAL), math.log(MAX_INTERVAL)
        for dr in target_drs:
            target = dr / 100
            lo = torch.full_like(ages[0], min_log, dtype=torch.float64)
            hi = torch.full_like(lo, max_log)
            for _ in range(30):
                mid = (lo + hi) * 0.5
                strength = self._strength(ages + mid.exp(), decay).masked_fill(~past, 0)
                go_right = self.recall(strength.sum(dim=0).log()) > target
                lo = torch.where(go_right, mid, lo)
                hi = torch.where(go_right, hi, mid)
            interval = ((lo + hi) * 0.5).exp()
            yield torch.where(
                lo == min_log, MIN_INTERVAL, torch.where(hi == max_log, MAX_INTERVAL, interval)
            )


class _Reviews:
    def __init__(self, user: UserData, mode: Mode, device: torch.device) -> None:
        frame = user.revlogs
        self.device = device
        cards = frame["card_id"]
        counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)
        order = np.argsort(cards.to_numpy(), kind="stable")
        self.review_idx = np.flatnonzero(counts)

        if mode == "day":
            elapsed = frame["elapsed_days"]
            keep = (elapsed.to_numpy() != 0) | (counts == 0)
        else:
            elapsed = frame["elapsed_seconds"] / SECONDS_PER_DAY
            keep = np.ones(len(frame), dtype=bool)
        # The reference builds each sp by cumulatively summing nonnegative per-card gaps.
        self.times = elapsed.clip(lower=0).groupby(cards, sort=False).cumsum().to_numpy()
        self.history = self.times[order[keep[order]]]
        self.labels = frame["rating"].to_numpy() > 1
        positions = np.empty_like(order)
        positions[order] = np.arange(len(order))
        retained = np.concatenate(([0], keep[order].cumsum()))
        self.ends = retained[positions]
        self.lengths = self.ends - retained[positions - counts]
        self.eligible = np.flatnonzero(
            (counts > 0) & (elapsed.to_numpy() > 0) & (self.lengths < MAX_SEQ_LEN)
        )

    def batches(self, rows: np.ndarray) -> Iterator[np.ndarray]:
        order = np.argsort(self.lengths[rows], kind="stable")
        for start in range(0, len(order), BATCH_SIZE):
            yield order[start : start + BATCH_SIZE]

    def batch(self, rows: np.ndarray) -> tuple[Tensor, Tensor]:
        lengths = self.lengths[rows]
        offsets = np.arange(lengths.max() + 1)[:, None]
        ends = self.ends[rows]
        indices = np.minimum(ends - lengths + offsets, ends - 1)
        sp = np.where(offsets < lengths, self.history[indices], self.times[rows])
        return torch.as_tensor(sp, device=self.device), torch.as_tensor(lengths, device=self.device)


def _fit(model: ACTRModel, reviews: _Reviews, rows: np.ndarray) -> None:
    batches = [rows[batch] for batch in reviews.batches(rows)]

    def loss(batch: np.ndarray) -> Tensor:
        sp, lengths = reviews.batch(batch)
        labels = torch.as_tensor(reviews.labels[batch], dtype=model.w.dtype, device=reviews.device)
        columns = torch.arange(len(batch), device=reviews.device)
        return F.binary_cross_entropy(
            model.forward(sp)[lengths - 1, columns], labels, reduction="sum"
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches) * N_EPOCHS)
    generator = torch.Generator().manual_seed(2023)
    best_loss = math.inf
    best_w = model.w.detach().clone()
    for epoch in range(N_EPOCHS + 1):
        with torch.no_grad():
            score = sum(loss(batch).item() for batch in batches)
            if score < best_loss:
                best_loss = score
                best_w = model.w.clone()
        if epoch == N_EPOCHS:
            break
        for i in torch.randperm(len(batches), generator=generator).tolist():
            optimizer.zero_grad()
            loss(batches[i]).backward()
            optimizer.step()
            schedule.step()
            model.clip_parameters()

    # ACT-R's reference Trainer returns the best checkpoint via benchmark_state().
    with torch.no_grad():
        model.w.copy_(model.w.new_tensor([round(w, 4) for w in best_w.tolist()]))


@register_scheduler("act_r")
class ACTRScheduler:
    name = "act_r"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        reviews = _Reviews(user, mode, self.device)
        review_idx = reviews.review_idx
        p_recall = np.empty(len(review_idx), dtype=np.float32)
        intervals = {dr: np.empty(len(review_idx), dtype=np.float64) for dr in target_drs}
        model = ACTRModel().to(self.device)

        @torch.no_grad()
        def predict(start: int, stop: int) -> None:
            rows = review_idx[start:stop]
            for batch in reviews.batches(rows):
                sp, lengths = reviews.batch(rows[batch])
                columns = torch.arange(len(batch), device=self.device)
                m = model.activations(sp)
                positions = start + batch
                p_recall[positions] = model.recall(m[lengths, columns]).cpu().numpy()
                if intervals:
                    ages = sp[lengths - 1, columns] - sp[:-1]
                    past = torch.arange(len(sp) - 1, device=self.device)[:, None] < lengths
                    for values, solved in zip(
                        intervals.values(), model.intervals(ages, m[:-1], past, list(intervals))
                    ):
                        values[positions] = solved.cpu().numpy()

        start = 0
        for count in REFIT_REVIEW_COUNTS:
            if count > len(reviews.eligible):
                break
            # Predict the milestone review before using its outcome.
            stop = int(np.searchsorted(review_idx, reviews.eligible[count - 1], side="right"))
            if stop == len(review_idx):
                break
            predict(start, stop)
            model = ACTRModel().to(self.device)
            _fit(model, reviews, reviews.eligible[:count])
            start = stop
        predict(start, len(review_idx))
        return PredictionOutput(review_idx, p_recall, intervals)
