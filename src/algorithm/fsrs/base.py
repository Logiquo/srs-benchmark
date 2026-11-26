from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from torch import Tensor, nn
from torch.nn import functional as F

from algorithm.base import PredictionOutput
from benchmark.config import Mode
from benchmark.data import UserData

REFIT_REVIEW_COUNTS: tuple[int, ...] = tuple(2**k for k in range(6, 25))  # 64, 128, 256, ...


class ReviewSequences:
    """Store each card history once and gather bounded prefixes in batches."""

    def __init__(
        self,
        user: UserData,
        mode: Mode,
        max_seq_len: int = 64,
        *,
        include_short_term: bool = True,
    ) -> None:
        frame = user.revlogs
        column, scale = ("elapsed_seconds", 86400) if mode == "sec" else ("elapsed_days", 1)
        elapsed = frame[column].to_numpy(dtype=np.float64)
        ratings = frame["rating"].to_numpy()
        order = np.argsort(frame["card_id"].to_numpy(), kind="stable")
        positions = np.empty_like(order)
        positions[order] = np.arange(len(order))

        counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)
        self.review_idx = np.flatnonzero(counts)
        keep = (
            np.ones(len(frame), dtype=bool)
            if mode == "sec" or include_short_term
            else (elapsed != 0) | (counts == 0)
        )
        retained = np.concatenate(([0], keep[order].cumsum()))
        self.ends = retained[positions]
        raw_lengths = self.ends - retained[positions - counts]
        self.eligible = np.flatnonzero((counts > 0) & (raw_lengths <= max_seq_len) & (elapsed > 0))
        self.lengths = raw_lengths.clip(max=max_seq_len)
        self.elapsed = elapsed.clip(min=0) / scale
        self.labels = (ratings > 1).astype(np.float32)
        history = order[keep[order]]
        self.events = np.column_stack((self.elapsed[history], ratings[history])).astype(np.float32)

    def batch(self, rows: np.ndarray, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        lengths = self.lengths[rows]
        offsets = np.arange(lengths.max())[:, None]
        starts = self.ends[rows] - lengths
        history = self.events[starts + np.minimum(offsets, lengths - 1)]
        history[offsets >= lengths] = 0
        return (
            torch.as_tensor(history, device=device),
            torch.as_tensor(self.elapsed[rows], dtype=torch.float32, device=device),
            torch.as_tensor(lengths, device=device),
        )


def fit_initial_stabilities(
    reviews: ReviewSequences,
    rows: np.ndarray,
    prior_values: tuple[float, ...],
    forgetting_curve: Callable[..., pd.Series | Tensor],
    mode: Mode,
    s_min: float,
    init_s_max: float,
) -> np.ndarray:
    """Fit initial stability per rating from second reviews and fill missing ratings."""
    second_rows = rows[reviews.lengths[rows] == 1]
    first_ratings = reviews.events[reviews.ends[second_rows] - 1, 1]
    prior = np.array(prior_values)
    estimates = {}
    counts = {}
    if len(second_rows):
        average_recall = reviews.labels[rows].mean(dtype=np.float64)
        grouped = (
            pd.DataFrame({
                "rating": first_ratings.astype(int) - 1,
                "elapsed": reviews.elapsed[second_rows],
                "label": reviews.labels[second_rows].astype(np.float64),
            })
            .groupby(["rating", "elapsed"], as_index=False)
            .agg(recall=("label", "mean"), count=("label", "count"))
        )
        for index, group in grouped.groupby("rating"):
            default = prior[index] # type: ignore
            recall, count = group["recall"], group["count"]
            if mode == "day":
                recall = (recall * count + average_recall) / (count + 1)

            def loss(
                stability: np.ndarray, elapsed: pd.Series, recall: pd.Series,
                count: pd.Series, default: float,
            ) -> float | np.ndarray:
                predicted = forgetting_curve(elapsed, stability)
                logloss = sum(
                    -(recall * np.log(predicted) + (1 - recall) * np.log(1 - predicted))
                    * count
                )
                l1 = np.abs(stability - default) / 16 if mode == "day" else 0
                return logloss + l1

            n_reviews = int(count.to_numpy().sum())
            result = minimize(
                loss, default, args=(group["elapsed"], recall, count, default),
                bounds=((s_min, init_s_max),),
                options={"maxiter": n_reviews},
            )
            estimates[index] = result.x[0]
            counts[index] = n_reviews

    for lower, upper in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)):
        if lower in estimates and upper in estimates and estimates[lower] > estimates[upper]:
            if counts[lower] > counts[upper]:
                estimates[upper] = estimates[lower]
            else:
                estimates[lower] = estimates[upper]

    known = tuple(estimates)
    if len(known) == 1:
        index = known[0]
        initial = prior * (estimates[index] / prior[index])
    elif not known:
        initial = prior
    else:
        # These coordinates encode the reference's geometric weights 0.41 and 0.54.
        positions = (1 - 1 / 0.41, 0, 1, 1 / 0.54)
        neighbors = ((1, 2), (0, 2), (1, 3), (1, 2))
        for index in range(4):
            if index not in estimates:
                left, right = known if len(known) == 2 else neighbors[index]
                fraction = (positions[index] - positions[left]) / (
                    positions[right] - positions[left]
                )
                estimates[index] = estimates[left] ** (1 - fraction) * estimates[right] ** fraction
        initial = np.array([estimates[index] for index in range(4)])
    return initial.clip(s_min, init_s_max)


def stability_after_success(w: Tensor, state: Tensor, recall: Tensor, rating: Tensor) -> Tensor:
    stability, difficulty = state.unbind(dim=1)
    hard_penalty = torch.where(rating == 2, w[15], 1)
    easy_bonus = torch.where(rating == 4, w[16], 1)
    return stability * (
        1
        + torch.exp(w[8])
        * (11 - difficulty)
        * stability.pow(-w[9])
        * (torch.exp((1 - recall) * w[10]) - 1)
        * hard_penalty
        * easy_bonus
    )


def stability_after_failure(w: Tensor, state: Tensor, recall: Tensor) -> Tensor:
    stability, difficulty = state.unbind(dim=1)
    return (
        w[11]
        * difficulty.pow(-w[12])
        * ((stability + 1).pow(w[13]) - 1)
        * torch.exp((1 - recall) * w[14])
    )


def l2_prior_penalty(w: Tensor, prior: Tensor, stddev: Tensor) -> Tensor:
    stddev = stddev.to(w)
    return ((w - prior).square() / stddev.square()).sum()


def recency_weights(
    size: int, *, floor: float = 0.25, power: float = 3, endpoint: bool = True
) -> np.ndarray:
    progress = np.linspace(0, 1, size, endpoint=endpoint)
    return (floor + (1 - floor) * progress**power).astype(np.float32)


class FSRSBase(nn.Module, ABC):
    init_w: tuple[float, ...]
    state_size: int
    lr = 0.04
    betas: tuple[float, float] = (0.9, 0.999)
    n_epoch = 5
    batch_size = 512
    init_s_max = 100.0
    s_max = 36500.0
    recency_weights = staticmethod(recency_weights)

    def __init__(self, mode: Mode) -> None:
        super().__init__()
        self.mode: Mode = mode
        self.s_min = 0.0001 if mode == "sec" else 0.01
        self.w = nn.Parameter(torch.tensor(self.default_w(mode), dtype=torch.float32))

    @classmethod
    def default_w(cls, mode: Mode) -> tuple[float, ...]:
        return cls.init_w

    @abstractmethod
    def step(self, review: Tensor, state: Tensor) -> Tensor: ...

    @abstractmethod
    def recall(self, elapsed: Tensor, state: Tensor) -> Tensor: ...

    @abstractmethod
    def interval(self, state: Tensor, target: float) -> Tensor: ...

    @abstractmethod
    def clipper(self) -> None: ...

    def initialize_parameters(self, reviews: ReviewSequences, rows: np.ndarray) -> None:
        pass

    def filter_training_rows(self, reviews: ReviewSequences, rows: np.ndarray) -> np.ndarray:
        return rows

    def apply_gradient_constraints(self) -> None:
        pass

    def penalty(self, batch_size: int) -> Tensor | float:
        return 0.0

    def forward(self, inputs: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if state is None:
            state = inputs.new_zeros((inputs.shape[1], self.state_size))
        outputs = []
        for review in inputs:
            state = self.step(review, state)
            outputs.append(state)
        return torch.stack(outputs), state

    def memory_state(self, inputs: Tensor, lengths: Tensor) -> Tensor:
        states, _ = self(inputs)
        return states[lengths - 1, torch.arange(len(lengths), device=lengths.device)]



def fit(
    model: FSRSBase, reviews: ReviewSequences, rows: np.ndarray, use_recency_weighting: bool
) -> None:
    model.initialize_parameters(reviews, rows)
    training_rows = model.filter_training_rows(reviews, rows)
    if not len(training_rows):
        return

    device = model.w.device
    weights = (
        model.recency_weights(len(rows))[np.isin(rows, training_rows)]
        if use_recency_weighting
        else np.ones(len(training_rows), dtype=np.float32)
    )
    rows = training_rows
    order = np.argsort(reviews.lengths[rows], kind="stable")
    batches = [order[i : i + model.batch_size] for i in range(0, len(rows), model.batch_size)]
    optimizer = torch.optim.Adam(model.parameters(), lr=model.lr, betas=model.betas)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(batches) * model.n_epoch
    )
    generator = torch.Generator().manual_seed(2023)

    def loss(batch: np.ndarray) -> Tensor:
        selected = rows[batch]
        inputs, elapsed, lengths = reviews.batch(selected, device)
        predicted = model.recall(elapsed, model.memory_state(inputs, lengths))
        labels = torch.as_tensor(reviews.labels[selected], device=device)
        weight = torch.as_tensor(weights[batch], device=device)
        return (F.binary_cross_entropy(predicted, labels, reduction="none") * weight).sum()

    best_loss = float("inf")
    best_w = model.w.detach().clone()
    for epoch in range(model.n_epoch + 1):
        with torch.no_grad():
            epoch_loss = sum(
                loss(batch).item() + float(model.penalty(len(batch)) / len(rows))
                for batch in batches
            )
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                best_w.copy_(model.w)
        if epoch == model.n_epoch:
            break
        for index in torch.randperm(len(batches), generator=generator).tolist():
            optimizer.zero_grad()
            batch = batches[index]
            (loss(batch) + model.penalty(len(batch)) / len(rows)).backward()
            model.apply_gradient_constraints()
            optimizer.step()
            schedule.step()
            model.clipper()
    with torch.no_grad():
        model.w.copy_(best_w)


class FSRSScheduler:
    model_type: type[FSRSBase]
    supported_modes: tuple[Mode, ...] = ("day", "sec")
    include_short_term: bool = True

    def __init__(
        self,
        device: torch.device | str = "cpu",
        *,
        use_recency_weighting: bool = False,
        default_only: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.use_recency_weighting = use_recency_weighting
        self.default_only = default_only

    def _build_model(self, mode: Mode) -> FSRSBase:
        return self.model_type(mode).to(self.device)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        reviews = ReviewSequences(user, mode, include_short_term=self.include_short_term)
        review_idx = reviews.review_idx
        p_recall = np.empty(len(review_idx), dtype=np.float32)
        intervals = {dr: np.empty_like(p_recall) for dr in target_drs}

        start = 0
        model = self._build_model(mode)
        for count in (() if self.default_only else REFIT_REVIEW_COUNTS):
            if count > len(reviews.eligible):
                break
            # The milestone review becomes training data after its own prediction.
            stop = int(np.searchsorted(review_idx, reviews.eligible[count - 1], side="right"))
            if stop == len(review_idx):
                break
            self._predict(model, reviews, slice(start, stop), p_recall, intervals)
            model = self._build_model(mode)
            fit(model, reviews, reviews.eligible[:count], self.use_recency_weighting)
            start = stop
        self._predict(model, reviews, slice(start, len(review_idx)), p_recall, intervals)
        return PredictionOutput(review_idx, p_recall, intervals)

    @torch.no_grad()
    def _predict(
        self,
        model: FSRSBase,
        reviews: ReviewSequences,
        segment: slice,
        p_recall: np.ndarray,
        intervals: dict[int, np.ndarray],
    ) -> None:
        rows = reviews.review_idx[segment]
        order = np.argsort(reviews.lengths[rows], kind="stable")
        for start in range(0, len(rows), model.batch_size):
            batch = order[start : start + model.batch_size]
            inputs, elapsed, lengths = reviews.batch(rows[batch], self.device)
            state = model.memory_state(inputs, lengths)
            p_recall[segment][batch] = model.recall(elapsed, state).cpu().numpy()
            for dr, values in intervals.items():
                values[segment][batch] = model.interval(state, dr / 100).cpu().numpy()
