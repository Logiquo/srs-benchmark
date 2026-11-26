from __future__ import annotations

import math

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

_LOG_09 = math.log(0.9)


class FSRS6(FSRSBase):
    state_size = 2
    _bounds: Tensor
    init_w_tensor: Tensor
    init_w = (
        0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722,
        0.1666, 0.796, 1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425,
        0.0912, 0.0658, 0.1542,
    )
    gamma = 1.0
    default_params_stddev_tensor = torch.tensor(
        [6.43, 9.66, 17.58, 27.85, 0.57, 0.28, 0.6, 0.12, 0.39, 0.18, 0.33, 0.3,
         0.09, 0.16, 0.57, 0.25, 1.03, 0.31, 0.32, 0.14, 0.27]
    )
    bounds = (
        (1, 0.001, 0.001, 0.001, 0, 0, 0.001, 0.001, 0.001, 0.001, 0, 0, 1, 0, 0, 0, 0.1),
        (10, 4, 4, 0.75, 4.5, 0.8, 3.5, 5, 0.25, 0.9, 4, 1, 6, 2, 2, 0.8, 0.8),
    )

    def __init__(self, mode: Mode) -> None:
        super().__init__(mode)
        self.s_min = 0.0001 if mode == "sec" else 0.001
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

    @staticmethod
    def _decay_factor(decay: Tensor | float) -> Tensor | float:
        if torch.is_tensor(decay):
            return (_LOG_09 * decay.pow(-1.0)).clamp(max=60.0).exp() - 1.0
        return math.exp(min(_LOG_09 / decay, 60.0)) - 1.0

    def forgetting_curve(
        self, elapsed: Tensor, stability: Tensor, decay: Tensor | float = -init_w[20]
    ) -> Tensor:
        # Initial stability fitting calls this method with the default decay.
        return (1 + self._decay_factor(decay) * elapsed / stability) ** decay

    def recall(self, elapsed: Tensor, state: Tensor) -> Tensor:
        return self.forgetting_curve(elapsed, state[:, 0], -self.w[20])

    def interval(self, state: Tensor, target: float) -> Tensor:
        decay = -self.w[20]
        return state[:, 0] * ((target ** (1 / decay) - 1) / self._decay_factor(decay))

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
        stability = state[:, 0]
        sinc = torch.exp(self.w[17] * (rating - 3 + self.w[18])) * stability.pow(-self.w[19])
        return stability * torch.where(rating >= 2, sinc.clamp(min=1), sinc)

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


@register_scheduler("fsrs_v6")
class FSRSv6(FSRSScheduler):
    name = "fsrs_v6"
    model_type = FSRS6


@register_scheduler("fsrs_v6_default")
class FSRSv6Default(FSRSv6):
    name = "fsrs_v6_default"

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__(device, default_only=True)


@register_scheduler("fsrs_v6_recency")
class FSRSv6Recency(FSRSv6):
    name = "fsrs_v6_recency"

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__(device, use_recency_weighting=True)
