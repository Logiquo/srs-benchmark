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
    l2_prior_penalty,
    stability_after_failure,
    stability_after_success,
)


class FSRS5(FSRSBase):
    state_size = 2
    _bounds: Tensor
    init_w_tensor: Tensor
    init_w = (
        0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575,
        0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621,
    )
    gamma = 1.0
    default_params_stddev_tensor = torch.tensor(
        [6.61, 9.52, 17.69, 27.74, 0.55, 0.28, 0.67, 0.12, 0.4, 0.18, 0.34, 0.27,
         0.08, 0.14, 0.57, 0.25, 1.03, 0.27, 0.39]
    )
    bounds = (
        (1, 0.001, 0.001, 0.001, 0, 0, 0.001, 0.001, 0.001, 0.001, 0, 0, 1, 0, 0),
        (10, 4, 4, 0.75, 4.5, 0.8, 3.5, 5, 0.25, 0.9, 4, 1, 6, 2, 2),
    )
    decay = -0.5
    factor = 0.9 ** (1 / decay) - 1

    def __init__(self, mode: Mode) -> None:
        super().__init__(mode)
        self.register_buffer("_bounds", self.w.new_tensor(self.bounds))
        self.register_buffer("init_w_tensor", self.w.detach().clone(), persistent=False)

    @classmethod
    def init_s_prior(cls) -> tuple[float, ...]:
        return cls.init_w[:4]

    @torch.no_grad()
    def initialize_parameters(self, reviews: ReviewSequences, rows: np.ndarray) -> None:
        initial = fit_initial_stabilities(
            reviews, rows, self.init_s_prior(), self.forgetting_curve,
            self.mode, self.s_min, self.init_s_max,
        )
        self.w[:4].copy_(self.w.new_tensor(initial))
        self.init_w_tensor = self.w.detach().clone()

    @torch.no_grad()
    def clipper(self) -> None:
        self.w[:4].clamp_(self.s_min, self.init_s_max)
        self.w[4:].clamp_(*self._bounds)

    def forgetting_curve(self, elapsed: Tensor, stability: Tensor) -> Tensor:
        return (1 + self.factor * elapsed / stability) ** self.decay

    def recall(self, elapsed: Tensor, state: Tensor) -> Tensor:
        return self.forgetting_curve(elapsed, state[:, 0])

    def interval(self, state: Tensor, target: float) -> Tensor:
        return state[:, 0] * ((target ** (1 / self.decay) - 1) / self.factor)

    def penalty(self, batch_size: int) -> Tensor:
        penalty = l2_prior_penalty(self.w, self.init_w_tensor, self.default_params_stddev_tensor)
        return penalty * batch_size * self.gamma

    def mean_reversion(self, init: Tensor, current: Tensor) -> Tensor:
        return self.w[7] * init + (1 - self.w[7]) * current

    def stability_after_success(self, state: Tensor, recall: Tensor, rating: Tensor) -> Tensor:
        return stability_after_success(self.w, state, recall, rating)

    def stability_after_failure(self, state: Tensor, recall: Tensor) -> Tensor:
        stability = stability_after_failure(self.w, state, recall)
        new_minimum_s = state[:, 0] / torch.exp(self.w[17] * self.w[18])
        return torch.minimum(stability, new_minimum_s)

    def stability_short_term(self, state: Tensor, rating: Tensor) -> Tensor:
        return state[:, 0] * torch.exp(self.w[17] * (rating - 3 + self.w[18]))

    def init_d(self, rating: int | Tensor) -> Tensor:
        return self.w[4] - torch.exp(self.w[5] * (rating - 1)) + 1

    def linear_damping(self, delta_d: Tensor, old_d: Tensor) -> Tensor:
        return delta_d * (10 - old_d) / 9

    def next_d(self, state: Tensor, rating: Tensor) -> Tensor:
        old_d = state[:, 1]
        delta_d = -self.w[6] * (rating - 3)
        return self.mean_reversion(self.init_d(4), old_d + self.linear_damping(delta_d, old_d))

    def step(self, review: Tensor, state: Tensor) -> Tensor:
        elapsed, rating = review.unbind(dim=1)
        if torch.equal(state, torch.zeros_like(state)):
            index = rating.long() - 1
            stability = torch.where((index >= 0) & (index < 4), self.w[index.clamp(0, 3)], 1.0)
            difficulty = self.init_d(rating)
        else:
            recall = self.recall(elapsed, state)
            short_term = elapsed < 1
            stability = torch.where(
                short_term,
                self.stability_short_term(state, rating),
                torch.where(
                    rating > 1,
                    self.stability_after_success(state, recall, rating),
                    self.stability_after_failure(state, recall),
                ),
            )
            difficulty = self.next_d(state, rating)
        stability = stability.clamp(self.s_min, self.s_max)
        return torch.stack((stability, difficulty.clamp(1, 10)), dim=1)


@register_scheduler("fsrs_v5")
class FSRSv5(FSRSScheduler):
    name = "fsrs_v5"
    model_type = FSRS5
