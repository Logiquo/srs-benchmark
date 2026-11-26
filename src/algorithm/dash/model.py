from __future__ import annotations

import math
from collections.abc import Callable, Iterator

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
WINDOWS = (1.0, 7.0, 30.0, math.inf)
TAU = (0.2434, 1.9739, 16.0090, 129.8426)


class DASHModel(nn.Module):
    init_w = (0.2024, 0.5967, 0.1255, 0.6039, -0.1485, 0.572, 0.0933, 0.4801, 0.787)
    init_mcm_w = (0.2783, 0.8131, 0.4252, 1.0056, -0.1527, 0.6455, 0.1409, 0.669, 0.843)
    init_short_w = (-0.1766, 0.4483, -0.3618, 0.5953, -0.5104, 0.8609, -0.3643, 0.6447, 1.2815)

    def __init__(self, mode: Mode, decay: bool = False) -> None:
        super().__init__()
        w = self.init_mcm_w if decay else self.init_w
        if mode == "sec":
            w = self.init_short_w
        self.decay = decay
        self.weight = nn.Parameter(torch.tensor([w[:8]], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor([w[8]], dtype=torch.float32))

    def forward(self, features: Tensor) -> Tensor:
        return F.linear(torch.log(features + 1), self.weight, self.bias).squeeze(-1).sigmoid()


class DASHActRModel(nn.Module):
    init_w = (1.4164, 0.516, -0.0564, 1.9223, 1.0549)

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(self.init_w, dtype=torch.float32))

    def forward(self, features: Tensor) -> Tensor:
        passed, age = features.unbind(dim=-1)
        age = age.clamp_min(0.1)
        decay = torch.where(age == 0.1, 0, age ** -self.w[1])
        activation = (decay * torch.where(passed == 0, self.w[2], self.w[3])).sum(dim=-1)
        return (self.w[0] * torch.log(1 + activation.clamp_min(0)) + self.w[4]).sigmoid()

    @torch.no_grad()
    def clip_parameters(self) -> None:
        self.w[:2].clamp_min_(0.001)


type DASHFamilyModel = DASHModel | DASHActRModel


class _HistoryBatch:
    def __init__(self, gaps: Tensor, passed: Tensor, lengths: Tensor) -> None:
        offsets = torch.arange(gaps.shape[1], device=gaps.device)
        self.valid = offsets < lengths[:, None]
        self.latest = offsets == lengths[:, None] - 1
        self.gaps = gaps.masked_fill(~self.valid | self.latest, 0)
        self.passed = passed & self.valid

    def features(self, elapsed: Tensor, model: DASHFamilyModel) -> Tensor:
        gaps = self.gaps + self.latest * elapsed[:, None]
        if isinstance(model, DASHActRModel):
            gaps = gaps.float()
            cumulative = gaps.cumsum(dim=-1)
            return self.act_r_features(gaps - cumulative + cumulative[:, -1:])
        ages = gaps.flip(-1).cumsum(dim=-1).flip(-1)
        values = []
        for window, tau in zip(WINDOWS, TAU):
            valid = self.valid & (ages <= window)
            weights = (-ages / tau).exp().masked_fill(~valid, 0) if model.decay else valid
            values.extend((weights.sum(dim=-1), (weights * self.passed).sum(dim=-1)))
        return torch.stack(values, dim=-1).float()

    def act_r_features(self, ages: Tensor) -> Tensor:
        return torch.stack((self.passed, ages.masked_fill(~self.valid, 0).float()), dim=-1)

    def curve(self, model: DASHFamilyModel) -> Callable[[Tensor], Tensor]:
        # Ages at the latest past review. Each candidate interval shifts them equally.
        ages = self.gaps.flip(-1).cumsum(dim=-1).flip(-1)
        if isinstance(model, DASHActRModel):
            return lambda elapsed: model.forward(self.act_r_features(ages + elapsed[:, None]))

        # Store newest-first prefix totals so each window only needs a cutoff lookup.
        # For MCM, exp(-(age + t)/tau) factors into exp(-age/tau) and exp(-t/tau).
        order = (
            self.valid.sum(dim=-1, keepdim=True)
            - 1
            - torch.arange(ages.shape[1], device=ages.device)
        ).clamp_min(0)
        ages = ages.gather(1, order).masked_fill(~self.valid, math.inf)
        passed = self.passed.gather(1, order)
        windows = ages.new_tensor(WINDOWS)
        tau = ages.new_tensor(TAU)
        weights = (
            (-ages[:, None, :] / tau[:, None]).exp() if model.decay else self.valid[:, None, :]
        )
        totals = torch.stack((weights, weights * passed[:, None, :]), dim=-1)
        prefix = F.pad(totals.cumsum(dim=2), (0, 0, 1, 0)).expand(-1, len(WINDOWS), -1, -1)

        def recall(elapsed: Tensor) -> Tensor:
            cutoff = windows - elapsed[:, None]
            ends = torch.searchsorted(ages, cutoff, right=True)
            counts = prefix.gather(2, ends[:, :, None, None].expand(-1, -1, 1, 2))
            counts = counts.squeeze(2)
            if model.decay:
                counts = counts * (-elapsed[:, None, None] / tau[:, None]).exp()
            return model.forward(counts.flatten(1).float())

        return recall


class _Reviews:
    def __init__(self, user: UserData, mode: Mode, device: torch.device) -> None:
        frame = user.revlogs
        self.device = device
        counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)
        order = np.argsort(frame["card_id"].to_numpy(), kind="stable")
        self.review_idx = np.flatnonzero(counts)
        days = frame["elapsed_days"].to_numpy(dtype=np.float64)
        if mode == "sec":
            elapsed = frame["elapsed_seconds"].to_numpy(dtype=np.float64) / SECONDS_PER_DAY
            keep = np.ones(len(frame), dtype=bool)
        else:
            elapsed = days
            # Day-mode features use the long-term history, retaining the initial review.
            keep = (days != 0) | (counts == 0)

        positions = np.empty_like(order)
        positions[order] = np.arange(len(order))
        retained = np.concatenate(([0], keep[order].cumsum()))
        self.ends = retained[positions]
        self.lengths = self.ends - retained[positions - counts]
        self.eligible = np.flatnonzero((counts > 0) & (elapsed > 0))
        self.elapsed = elapsed.clip(min=0)
        self.passed = frame["rating"].to_numpy() > 1
        history = order[keep[order]]
        self.gaps = self.elapsed[history]
        self.outcomes = self.passed[history]

    def batch(self, rows: np.ndarray) -> tuple[_HistoryBatch, Tensor]:
        lengths = self.lengths[rows]
        offsets = np.arange(lengths.max())
        ends = self.ends[rows, None]
        indices = np.minimum(ends - lengths[:, None] + offsets, ends - 1)
        next_indices = np.minimum(indices + 1, ends - 1)
        return (
            _HistoryBatch(
                torch.as_tensor(self.gaps[next_indices], device=self.device),
                torch.as_tensor(self.outcomes[indices], device=self.device),
                torch.as_tensor(lengths, device=self.device),
            ),
            torch.as_tensor(self.elapsed[rows], device=self.device),
        )


def _batches(rows: np.ndarray) -> Iterator[np.ndarray]:
    for start in range(0, len(rows), BATCH_SIZE):
        yield rows[start : start + BATCH_SIZE]


def _fit(model: DASHFamilyModel, reviews: _Reviews, rows: np.ndarray) -> None:
    if isinstance(model, DASHActRModel):
        lengths = reviews.lengths[rows]
        rows = rows[np.argsort(lengths, kind="stable")]

    batches = []
    for batch in _batches(rows):
        history, elapsed = reviews.batch(batch)
        labels = torch.as_tensor(reviews.passed[batch], dtype=torch.float32, device=reviews.device)
        batches.append((history.features(elapsed, model), labels))

    def loss(x: Tensor, y: Tensor) -> Tensor:
        return F.binary_cross_entropy(model.forward(x), y, reduction="none").sum()

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches) * N_EPOCHS)
    generator = torch.Generator().manual_seed(2023)
    best_loss = math.inf
    best_weights = tuple(p.detach().clone() for p in model.parameters())
    for epoch in range(N_EPOCHS + 1):
        with torch.no_grad():
            score = sum(loss(*batch).item() for batch in batches)
            if score < best_loss:
                best_loss = score
                best_weights = tuple(p.clone() for p in model.parameters())
        if epoch == N_EPOCHS:
            break
        for i in torch.randperm(len(batches), generator=generator).tolist():
            optimizer.zero_grad()
            loss(*batches[i]).backward()
            optimizer.step()
            schedule.step()
            if isinstance(model, DASHActRModel):
                model.clip_parameters()

    with torch.no_grad():
        for parameter, best in zip(model.parameters(), best_weights):
            parameter.copy_(best)
        if isinstance(model, DASHActRModel):
            # The reference reloads the selected ACT-R checkpoint at four decimal places.
            model.w.copy_(model.w.new_tensor([round(x, 4) for x in model.w.tolist()]))


def _invert(
    recall: Callable[[Tensor], Tensor],
    elapsed: Tensor,
    target: float,
    *,
    act_r: bool,
) -> Tensor:
    min_log, max_log = math.log(MIN_INTERVAL), math.log(MAX_INTERVAL)
    lo = torch.full_like(elapsed, min_log)
    hi = torch.full_like(elapsed, max_log)
    if act_r:
        # The latest trace becomes active immediately above the float32 cutoff.
        active = float(np.nextafter(np.float32(0.1), np.float32(math.inf)))
        lo = torch.where(recall(torch.full_like(elapsed, active)) > target, math.log(active), lo)
    for _ in range(30):
        mid = (lo + hi) * 0.5
        go_right = recall(mid.exp()) > target
        lo = torch.where(go_right, mid, lo)
        hi = torch.where(go_right, hi, mid)
    interval = torch.where(hi == max_log, MAX_INTERVAL, hi.exp())
    return torch.where(lo == min_log, MIN_INTERVAL, interval)


@register_scheduler("dash")
class DASHScheduler:
    name = "dash"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)

    def _new_model(self, mode: Mode) -> DASHFamilyModel:
        return DASHModel(mode)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        reviews = _Reviews(user, mode, self.device)
        review_idx = reviews.review_idx
        p_recall = np.empty(len(review_idx), dtype=np.float32)
        intervals = {dr: np.empty(len(review_idx), dtype=np.float64) for dr in target_drs}
        model = self._new_model(mode).to(self.device)
        eligible = reviews.eligible
        if isinstance(model, DASHActRModel):
            eligible = eligible[reviews.lengths[eligible] <= MAX_SEQ_LEN]

        @torch.no_grad()
        def predict(start: int, stop: int) -> None:
            rows = review_idx[start:stop]
            order = np.argsort(reviews.lengths[rows], kind="stable")
            for batch in _batches(order):
                history, elapsed = reviews.batch(rows[batch])
                positions = start + batch
                p_recall[positions] = model.forward(history.features(elapsed, model)).cpu().numpy()
                if intervals:
                    recall = history.curve(model)
                    for dr, values in intervals.items():
                        interval = _invert(
                            recall, elapsed, dr / 100, act_r=isinstance(model, DASHActRModel)
                        )
                        values[positions] = interval.cpu().numpy()

        start = 0
        for count in REFIT_REVIEW_COUNTS:
            if count > len(eligible):
                break
            # The milestone outcome becomes available only after its prediction.
            stop = int(np.searchsorted(review_idx, eligible[count - 1], side="right"))
            if stop == len(review_idx):
                break
            predict(start, stop)
            model = self._new_model(mode).to(self.device)
            _fit(model, reviews, eligible[:count])
            start = stop
        predict(start, len(review_idx))
        return PredictionOutput(review_idx, p_recall, intervals)


@register_scheduler("dash_mcm")
class DASHMCMScheduler(DASHScheduler):
    name = "dash_mcm"

    def _new_model(self, mode: Mode) -> DASHFamilyModel:
        return DASHModel(mode, decay=True)


@register_scheduler("dash_act_r")
class DASHActRScheduler(DASHScheduler):
    name = "dash_act_r"

    def _new_model(self, mode: Mode) -> DASHFamilyModel:
        return DASHActRModel()
