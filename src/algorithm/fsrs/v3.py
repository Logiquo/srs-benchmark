from __future__ import annotations

import math

import torch
from torch import Tensor

from algorithm.registry import register_scheduler
from benchmark.config import Mode

from .base import FSRSBase, FSRSScheduler


class FSRS3(FSRSBase):
    init_w = (
        0.9605, 1.7234, 4.8527, -1.1917, -1.2956, 0.0573, 1.7352,
        -0.1673, 1.065, 1.8907, -0.3832, 0.5867, 1.0721,
    )
    state_size = 2
    _bounds: Tensor

    def __init__(self, mode: Mode) -> None:
        super().__init__(mode)
        self.register_buffer(
            "_bounds",
            self.w.new_tensor(
                (
                    (0.1, 0.1, 1, -5, -5, 0.05, 0, -0.8, 0.01, 0.5, -2, 0.01, 0.01),
                    (10, 5, 10, -0.1, -0.1, 0.5, 2, -0.15, 1.5, 5, -0.01, 0.9, 2),
                )
            ),
        )

    @torch.no_grad()
    def clipper(self) -> None:
        self.w.clamp_(*self._bounds)

    def forgetting_curve(self, elapsed: Tensor, stability: Tensor) -> Tensor:
        return 0.9 ** (elapsed / stability)

    def recall(self, elapsed: Tensor, state: Tensor) -> Tensor:
        return self.forgetting_curve(elapsed, state[:, 0])

    def interval(self, state: Tensor, target: float) -> Tensor:
        return state[:, 0] * (math.log(target) / math.log(0.9))

    def mean_reversion(self, init: Tensor | float, current: Tensor) -> Tensor:
        return self.w[5] * init + (1 - self.w[5]) * current

    def stability_after_success(self, state: Tensor, difficulty: Tensor, recall: Tensor) -> Tensor:
        return state[:, 0] * (
            1
            + torch.exp(self.w[6])
            * (11 - difficulty)
            * torch.pow(state[:, 0], self.w[7])
            * (torch.exp((1 - recall) * self.w[8]) - 1)
        )

    def stability_after_failure(self, state: Tensor, difficulty: Tensor, recall: Tensor) -> Tensor:
        return (
            self.w[9]
            * torch.pow(difficulty, self.w[10])
            * torch.pow(state[:, 0], self.w[11])
            * torch.exp((1 - recall) * self.w[12])
        )

    def step(self, review: Tensor, state: Tensor) -> Tensor:
        elapsed, rating = review.unbind(dim=1)
        if torch.equal(state, torch.zeros_like(state)):
            stability = self.w[0] + self.w[1] * (rating - 1)
            difficulty = (self.w[2] + self.w[3] * (rating - 3)).clamp(1, 10)
        else:
            recall = self.forgetting_curve(elapsed, state[:, 0])
            difficulty = state[:, 1] + self.w[4] * (rating - 3)
            difficulty = self.mean_reversion(self.w[2], difficulty).clamp(1, 10)
            stability = torch.where(
                rating > 1,
                self.stability_after_success(state, difficulty, recall),
                self.stability_after_failure(state, difficulty, recall),
            )
        return torch.stack((stability.clamp(self.s_min, self.s_max), difficulty), dim=1)


@register_scheduler("fsrs_v3")
class FSRSv3(FSRSScheduler):
    name = "fsrs_v3"
    model_type = FSRS3
    include_short_term = False
