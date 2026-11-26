from __future__ import annotations

import math

import torch
from torch import Tensor

from algorithm.registry import register_scheduler
from benchmark.config import Mode

from .base import FSRSBase, FSRSScheduler


class FSRS1(FSRSBase):
    init_w = (2, 5, 3, -0.7, -0.2, 1, -0.3)
    state_size = 3
    _bounds: Tensor

    def __init__(self, mode: Mode) -> None:
        super().__init__(mode)
        self.register_buffer(
            "_bounds",
            self.w.new_tensor(
                ((0.1, 1, 0.01, -1, -1, 0.01, -1), (10, 10, 10, -0.01, -0.01, 10, -0.01))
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

    def step(self, review: Tensor, state: Tensor) -> Tensor:
        elapsed, rating = review.unbind(dim=1)
        w0, w1, w2, w3, w4, w5, w6 = self.w.unbind()
        rating_power = torch.pow(2, rating - 1)
        lapse = torch.relu(2 - rating)
        if torch.equal(state, torch.zeros_like(state)):
            stability = w0 * 0.25 * rating_power
            difficulty = w1 - rating + 3
            lapses = lapse
        else:
            old_s, old_d, old_lapses = state.unbind(dim=1)
            recall = self.forgetting_curve(elapsed, old_s)
            difficulty = torch.relu(old_d + recall - 0.25 * rating_power + 0.1)
            success = old_s * (
                1
                + torch.exp(w2)
                * torch.pow(difficulty + 0.1, w3)
                * torch.pow(old_s, w4)
                * (torch.exp((1 - recall) * w5) - 1)
            )
            failure = w0 * torch.exp(w6 * old_lapses)
            stability = torch.where(rating > 1, success, failure)
            lapses = old_lapses + lapse
        return torch.stack((stability.clamp(self.s_min, self.s_max), difficulty, lapses), dim=1)


@register_scheduler("fsrs_v1")
class FSRSv1(FSRSScheduler):
    name = "fsrs_v1"
    model_type = FSRS1
    include_short_term = False
