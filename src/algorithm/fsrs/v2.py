from __future__ import annotations

import math

import torch
from torch import Tensor

from algorithm.registry import register_scheduler
from benchmark.config import Mode

from .base import FSRSBase, FSRSScheduler


class FSRS2(FSRSBase):
    init_w = (1, 1, 1, -1, -1, 0.2, 3, -0.8, -0.2, 1.3, 2.6, -0.2, 0.6, 1.5)
    state_size = 2
    _bounds: Tensor

    def __init__(self, mode: Mode) -> None:
        super().__init__(mode)
        self.register_buffer(
            "_bounds",
            self.w.new_tensor(
                (
                    (0.1, 0.01, 1, -10, -10, 0, 0, -2, -2, 0.01, 0, -2, 0.01, 0.01),
                    (10, 10, 10, -0.01, -0.01, 1, 5, -0.01, -0.01, 2, 5, -0.01, 1, 2),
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
            * torch.pow(difficulty, self.w[7])
            * torch.pow(state[:, 0], self.w[8])
            * (torch.exp((1 - recall) * self.w[9]) - 1)
        )

    def stability_after_failure(self, state: Tensor, difficulty: Tensor, recall: Tensor) -> Tensor:
        return (
            self.w[10]
            * torch.pow(difficulty, self.w[11])
            * torch.pow(state[:, 0], self.w[12])
            * (torch.exp((1 - recall) * self.w[13]) - 1)
        )

    def step(self, review: Tensor, state: Tensor) -> Tensor:
        elapsed, rating = review.unbind(dim=1)
        if torch.equal(state, torch.zeros_like(state)):
            stability = self.w[0] * (self.w[1] * (rating - 1) + 1)
            difficulty = (self.w[2] * (self.w[3] * (rating - 4) + 1)).clamp(1, 10)
        else:
            recall = self.forgetting_curve(elapsed, state[:, 0])
            difficulty = state[:, 1] + self.w[4] * (rating - 3)
            difficulty = self.mean_reversion(self.w[2] * (-self.w[3] + 1), difficulty).clamp(1, 10)
            stability = torch.where(
                rating > 1,
                self.stability_after_success(state, difficulty, recall),
                self.stability_after_failure(state, difficulty, recall),
            )
        return torch.stack((stability.clamp(self.s_min, self.s_max), difficulty), dim=1)


@register_scheduler("fsrs_v2")
class FSRSv2(FSRSScheduler):
    name = "fsrs_v2"
    model_type = FSRS2
    include_short_term = False
