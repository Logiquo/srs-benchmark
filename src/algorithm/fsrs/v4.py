from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from algorithm.registry import register_scheduler
from benchmark.config import Mode

from .base import (
    FSRSBase,
    FSRSScheduler,
    ReviewSequences,
    fit_initial_stabilities,
    stability_after_failure,
    stability_after_success,
)


class FSRS4(FSRSBase):
    init_w = (
        0.4, 0.9, 2.3, 10.9, 4.93, 0.94, 0.86, 0.01, 1.49,
        0.14, 0.94, 2.18, 0.05, 0.34, 1.26, 0.29, 2.61,
    )
    state_size = 2
    _bounds: Tensor
    init_w_tensor: Tensor
    bounds = (
        (1, 0.1, 0.1, 0, 0, 0.1, 0.01, 0.5, 0.01, 0.01, 0.01, 0, 1),
        (10, 5, 5, 0.5, 3, 0.8, 2.5, 5, 0.2, 0.9, 2, 1, 4),
    )

    def __init__(self, mode: Mode) -> None:
        super().__init__(mode)
        self.register_buffer("_bounds", self.w.new_tensor(self.bounds))
        self.register_buffer("init_w_tensor", self.w.detach().clone(), persistent=False)

    @torch.no_grad()
    def clipper(self) -> None:
        self.w[4:].clamp_(*self._bounds)

    def forgetting_curve(self, elapsed: Tensor, stability: Tensor) -> Tensor:
        return (1 + elapsed / (9 * stability)) ** -1

    def recall(self, elapsed: Tensor, state: Tensor) -> Tensor:
        return self.forgetting_curve(elapsed, state[:, 0])

    def interval(self, state: Tensor, target: float) -> Tensor:
        return state[:, 0] * (9 * (1 / target - 1))

    def mean_reversion(self, init: Tensor, current: Tensor) -> Tensor:
        return self.w[7] * init + (1 - self.w[7]) * current

    def stability_after_success(self, state: Tensor, recall: Tensor, rating: Tensor) -> Tensor:
        return stability_after_success(self.w, state, recall, rating)

    def stability_after_failure(self, state: Tensor, recall: Tensor) -> Tensor:
        return stability_after_failure(self.w, state, recall)

    def step(self, review: Tensor, state: Tensor) -> Tensor:
        elapsed, rating = review.unbind(dim=1)
        if torch.equal(state, torch.zeros_like(state)):
            index = rating.long() - 1
            stability = torch.where((index >= 0) & (index < 4), self.w[index.clamp(0, 3)], 1.0)
            difficulty = self.w[4] - self.w[5] * (rating - 3)
        else:
            recall = self.forgetting_curve(elapsed, state[:, 0])
            stability = torch.where(
                rating > 1,
                self.stability_after_success(state, recall, rating),
                self.stability_after_failure(state, recall),
            )
            difficulty = state[:, 1] - self.w[6] * (rating - 3)
            difficulty = self.mean_reversion(self.w[4], difficulty)
        return torch.stack((stability.clamp(self.s_min, self.s_max), difficulty.clamp(1, 10)), dim=1)

    @classmethod
    def init_s_prior(cls) -> tuple[float, ...]:
        return FSRS4.init_w[:4]

    @torch.no_grad()
    def initialize_parameters(self, reviews: ReviewSequences, rows: np.ndarray) -> None:
        initial = fit_initial_stabilities(
            reviews, rows, self.init_s_prior(), self.forgetting_curve,
            self.mode, self.s_min, self.init_s_max,
        )
        self.w[:4].copy_(self.w.new_tensor(initial))
        self.init_w_tensor = self.w.detach().clone()

    def filter_training_rows(self, reviews: ReviewSequences, rows: np.ndarray) -> np.ndarray:
        return rows[reviews.lengths[rows] >= 2]

    def apply_gradient_constraints(self) -> None:
        if self.w.grad is not None:
            self.w.grad[:4].zero_()


@register_scheduler("fsrs_v4")
class FSRSv4(FSRSScheduler):
    name = "fsrs_v4"
    model_type = FSRS4
    include_short_term = False
