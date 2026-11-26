from __future__ import annotations

import math
from abc import ABC, abstractmethod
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
MAX_TRAIN_HISTORY = 64
SECONDS_PER_DAY = 86400
S_MAX = 36500.0
INIT_S_MAX = 100.0
LOG_RETENTION = math.log(0.9)
SUPPORTED_MODES: tuple[Mode, ...] = ("day", "sec")


def _elapsed(user: UserData, mode: Mode) -> np.ndarray:
    column, scale = ("elapsed_seconds", SECONDS_PER_DAY) if mode == "sec" else ("elapsed_days", 1)
    return user.revlogs[column].to_numpy(dtype=np.float64) / scale


def _intervals(ivl: np.ndarray, target_drs: list[int]) -> dict[int, np.ndarray]:
    return {dr: ivl * (math.log(dr / 100) / LOG_RETENTION) for dr in target_drs}


@register_scheduler("sm2")
class SM2Scheduler:
    name = "sm2"
    supported_modes = SUPPORTED_MODES

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        elapsed = _elapsed(user, mode)
        states: dict[int, tuple[float, float, int]] = {}
        rows: list[int] = []
        intervals: list[float] = []
        for row, (card, rating) in enumerate(
            user.revlogs[["card_id", "rating"]].itertuples(index=False, name=None)
        ):
            if card in states:
                ivl, ef, reps = states[card]
                rows.append(row)
                intervals.append(ivl)
                if mode == "day" and elapsed[row] == 0:
                    continue
            else:
                ivl, ef, reps = 0.0, 2.5, 0

            q = int(rating) + 1
            if q > 2:
                ivl = 1 if reps == 0 else 6 if reps == 1 else ivl * ef
                reps += 1
            else:
                ivl, reps = 1, 0
            ef = max(1.3, ef + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)))
            ivl = min(max(1, round(ivl + 0.01)), S_MAX)
            states[card] = ivl, ef, reps

        review_idx = np.array(rows, dtype=np.int64)
        ivl = np.array(intervals, dtype=np.float64)
        # Classic SM-2 has no forgetting curve and does not predict recall probabilities.
        recall = np.full(len(review_idx), np.nan, dtype=np.float32)
        return PredictionOutput(review_idx, recall, {dr: ivl.copy() for dr in target_drs})


class AnkiParameterClipper:
    @torch.no_grad()
    def __call__(self, w: Tensor) -> None:
        w[0:2].clamp_(1, 9999)
        w[2].clamp_(1.31, 5.0)
        w[3].clamp_(1, 5)
        w[4].clamp_(0.5, 1.3)
        w[5].clamp_(0, 1)
        w[6].clamp_(0.5, 2)


class SM2ParameterClipper:
    def __init__(self, s_min: float) -> None:
        self.s_min = s_min

    @torch.no_grad()
    def __call__(self, w: Tensor) -> None:
        w[0:2].clamp_(self.s_min, INIT_S_MAX)
        w[2].clamp_(1.3, 10.0)
        w[3].clamp_min_(0)
        w[4].clamp_min_(5)


class _TrainableModel(nn.Module, ABC):
    init_w: tuple[float, ...]
    clipper: AnkiParameterClipper | SM2ParameterClipper

    def __init__(self, mode: Mode) -> None:
        super().__init__()
        self.s_min = 0.0001 if mode == "sec" else 0.01
        self.w = nn.Parameter(torch.tensor(self.init_w, dtype=torch.float32))

    @abstractmethod
    def initial_state(self, event: Tensor) -> Tensor: ...

    @abstractmethod
    def step(self, event: Tensor, state: Tensor) -> Tensor: ...

    @staticmethod
    def forgetting_curve(elapsed: Tensor, ivl: Tensor) -> Tensor:
        return 0.9 ** (elapsed / ivl)

    def forward(self, history: Tensor) -> Tensor:
        """Return intervals after each event in a time-major batch."""
        state = self.initial_state(history[0])
        intervals = [state[:, 0]]
        for event in history[1:]:
            state = self.step(event, state)
            intervals.append(state[:, 0])
        return torch.stack(intervals)


class AnkiModel(_TrainableModel):
    init_w = (1, 4, 2.5, 1.3, 1.2, 0, 1)
    clipper = AnkiParameterClipper()

    def passing_early_review_intervals(
        self, rating: Tensor, ease: Tensor, ivl: Tensor, days_late: Tensor
    ) -> Tensor:
        elapsed = ivl + days_late
        good = torch.maximum(elapsed * ease, ivl)
        hard = torch.maximum(elapsed * self.w[4], ivl * self.w[4] / 2)
        easy = good * (self.w[3] - (self.w[3] - 1) / 2)
        return torch.where(rating == 2, hard, torch.where(rating == 3, good, easy))

    def passing_nonearly_review_intervals(
        self, rating: Tensor, ease: Tensor, ivl: Tensor, days_late: Tensor
    ) -> Tensor:
        hard = ivl * self.w[4]
        good = (ivl + days_late / 2) * ease
        easy = (ivl + days_late) * ease * self.w[3]
        return torch.where(rating == 2, hard, torch.where(rating == 3, good, easy))

    def _bounded_state(self, ivl: Tensor, ease: Tensor) -> Tensor:
        ivl = torch.maximum(F.leaky_relu(ivl - 1) + 1, ivl).clamp(self.s_min, S_MAX)
        return torch.stack((ivl, ease.clamp(1.3, 5.5)), dim=1)

    def initial_state(self, event: Tensor) -> Tensor:
        ivl = torch.where(event[:, 1] < 4, self.w[0], self.w[1])
        return self._bounded_state(ivl, torch.ones_like(ivl) * self.w[2])

    def step(self, event: Tensor, state: Tensor) -> Tensor:
        elapsed, rating = event.unbind(dim=1)
        ivl, ease = state.unbind(dim=1)
        days_late = elapsed - ivl
        passing_ivl = torch.where(
            days_late < 0,
            self.passing_early_review_intervals(rating, ease, ivl, days_late),
            self.passing_nonearly_review_intervals(rating, ease, ivl, days_late),
        )
        new_ivl = torch.where(rating == 1, ivl * self.w[5], passing_ivl * self.w[6])
        new_ease = torch.where(
            rating == 1,
            ease - 0.2,
            torch.where(rating == 2, ease - 0.15, torch.where(rating == 4, ease + 0.15, ease)),
        )
        return self._bounded_state(new_ivl, new_ease)


class SM2TrainableModel(_TrainableModel):
    init_w = (1, 6, 2.5, 0.02, 7, 0.18)

    def __init__(self, mode: Mode) -> None:
        super().__init__(mode)
        self.clipper = SM2ParameterClipper(self.s_min)

    def initial_state(self, event: Tensor) -> Tensor:
        zero = torch.zeros_like(event[:, 1])
        state = torch.stack((zero, torch.ones_like(zero) * self.w[2], zero), dim=1)
        return self.step(event, state)

    def step(self, event: Tensor, state: Tensor) -> Tensor:
        rating = event[:, 1]
        ivl, ef, reps = state.unbind(dim=1)
        new_reps = torch.where(rating > 1, reps + 1, torch.ones_like(reps))
        new_ivl = torch.where(
            new_reps == 1, self.w[0], torch.where(new_reps == 2, self.w[1], ivl * ef)
        )
        q = rating + 1
        new_ef = ef - self.w[3] * (q - self.w[4]) ** 2 + self.w[5]
        return torch.stack(
            (new_ivl.clamp(self.s_min, S_MAX), new_ef.clamp(1.3, 10.0), new_reps), dim=1
        )


class _Reviews:
    def __init__(self, user: UserData, mode: Mode) -> None:
        frame = user.revlogs
        cards = frame["card_id"]
        counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)
        order = np.argsort(cards.to_numpy(), kind="stable")
        positions = np.empty_like(order)
        positions[order] = np.arange(len(order))

        elapsed = _elapsed(user, mode)
        self.elapsed = elapsed.clip(min=0)
        self.review_idx = np.flatnonzero(counts)
        keep = (elapsed != 0) | (counts == 0) if mode == "day" else np.ones_like(counts, bool)
        retained = np.concatenate(([0], keep[order].cumsum()))
        self.ends = retained[positions]
        self.lengths = self.ends - retained[positions - counts]
        self.eligible = np.flatnonzero(
            (counts > 0) & (self.elapsed > 0) & (self.lengths <= MAX_TRAIN_HISTORY)
        )
        ratings = frame["rating"].to_numpy()
        self.labels = ratings > 1
        history = order[keep[order]]
        self.events = np.column_stack((self.elapsed[history], ratings[history])).astype(np.float32)

    def batches(self, rows: np.ndarray) -> Iterator[np.ndarray]:
        order = np.argsort(self.lengths[rows], kind="stable")
        for start in range(0, len(order), BATCH_SIZE):
            yield order[start : start + BATCH_SIZE]

    def batch(self, rows: np.ndarray, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        lengths = self.lengths[rows]
        offsets = np.arange(lengths.max())[:, None]
        starts = self.ends[rows] - lengths
        history = self.events[starts + np.minimum(offsets, lengths - 1)]
        history[offsets >= lengths] = 0
        return (
            torch.as_tensor(history, device=device),
            torch.as_tensor(lengths - 1, device=device),
            torch.as_tensor(self.elapsed[rows], dtype=torch.float32, device=device),
        )


def _fit(model: _TrainableModel, reviews: _Reviews, rows: np.ndarray) -> None:
    device = model.w.device
    batches = []
    for batch in reviews.batches(rows):
        selected = rows[batch]
        labels = torch.as_tensor(reviews.labels[selected], dtype=torch.float32, device=device)
        batches.append((*reviews.batch(selected, device), labels))

    def loss(history: Tensor, last: Tensor, elapsed: Tensor, labels: Tensor) -> Tensor:
        ivl = model.forward(history)[last, torch.arange(len(last), device=device)]
        return F.binary_cross_entropy(model.forgetting_curve(elapsed, ivl), labels, reduction="sum")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches) * N_EPOCHS)
    generator = torch.Generator().manual_seed(2023)
    best_loss = math.inf
    best_w = model.w.detach().clone()
    for epoch in range(N_EPOCHS + 1):
        with torch.no_grad():
            score = sum(loss(*batch).item() for batch in batches)
            if score < best_loss:
                best_loss = score
                best_w = model.w.clone()
        if epoch == N_EPOCHS:
            break
        for i in torch.randperm(len(batches), generator=generator).tolist():
            optimizer.zero_grad()
            loss(*batches[i]).backward()
            optimizer.step()
            schedule.step()
            model.clipper(model.w)

    # The reference Trainer returns benchmark_state(), with weights rounded to four decimals.
    with torch.no_grad():
        model.w.copy_(model.w.new_tensor([round(w, 4) for w in best_w.tolist()]))


class _TrainableScheduler:
    name: str
    supported_modes = SUPPORTED_MODES
    model_type: type[_TrainableModel]

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        reviews = _Reviews(user, mode)
        review_idx = reviews.review_idx
        recall = np.empty(len(review_idx), dtype=np.float32)
        base_intervals = np.empty_like(recall)
        model = self.model_type(mode).to(self.device)

        @torch.no_grad()
        def predict(start: int, stop: int) -> None:
            rows = review_idx[start:stop]
            for batch in reviews.batches(rows):
                history, last, elapsed = reviews.batch(rows[batch], self.device)
                ivl = model.forward(history)[last, torch.arange(len(last), device=self.device)]
                base_intervals[start + batch] = ivl.cpu().numpy()
                recall[start + batch] = model.forgetting_curve(elapsed, ivl).cpu().numpy()

        start = 0
        for count in REFIT_REVIEW_COUNTS:
            if count > len(reviews.eligible):
                break
            # Include the milestone outcome only after predicting the milestone review.
            stop = int(np.searchsorted(review_idx, reviews.eligible[count - 1], side="right"))
            if stop == len(review_idx):
                break
            predict(start, stop)
            model = self.model_type(mode).to(self.device)
            _fit(model, reviews, reviews.eligible[:count])
            start = stop
        predict(start, len(review_idx))
        return PredictionOutput(review_idx, recall, _intervals(base_intervals, target_drs))


@register_scheduler("sm2_anki")
class AnkiScheduler(_TrainableScheduler):
    name = "sm2_anki"
    model_type = AnkiModel


@register_scheduler("sm2_trainable")
class SM2TrainableScheduler(_TrainableScheduler):
    name = "sm2_trainable"
    model_type = SM2TrainableModel
