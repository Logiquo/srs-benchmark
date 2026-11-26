from __future__ import annotations

import torch
from torch import Tensor

from algorithm.registry import register_scheduler
from benchmark.config import Mode

from .base import FSRSScheduler
from .v4 import FSRS4


class FSRS4_5(FSRS4):
    init_w = (
        0.4872, 1.4003, 3.7145, 13.8206, 5.1618, 1.2298, 0.8975, 0.031, 1.6474,
        0.1367, 1.0461, 2.1072, 0.0793, 0.3246, 1.587, 0.2272, 2.8755,
    )
    init_w_sec = (
        0.0012, 0.0826, 0.8382, 26.2146, 4.8622, 1.0311, 0.8295, 0.0379, 2.0884,
        0.4704, 1.2009, 1.7196, 0.1874, 0.1593, 1.5636, 0.2358, 3.3175,
    )
    bounds = (
        (0, 0.01, 0.01, 0, 0, 0, 0.01, 0.2, 0.01, 0.01, 0.01, 0, 1),
        (10, 5, 5, 0.8, 6, 0.8, 5, 6, 0.4, 0.9, 4, 1, 10),
    )
    decay = -0.5
    factor = 0.9 ** (1 / decay) - 1

    @classmethod
    def default_w(cls, mode: Mode) -> tuple[float, ...]:
        return cls.init_w_sec if mode == "sec" else cls.init_w

    def forgetting_curve(self, elapsed: Tensor, stability: Tensor) -> Tensor:
        return (1 + self.factor * elapsed / stability) ** self.decay

    def interval(self, state: Tensor, target: float) -> Tensor:
        return state[:, 0] * ((target ** (1 / self.decay) - 1) / self.factor)

    def stability_after_failure(self, state: Tensor, recall: Tensor) -> Tensor:
        return torch.minimum(super().stability_after_failure(state, recall), state[:, 0])


@register_scheduler("fsrs_v4_5")
class FSRSv4dot5(FSRSScheduler):
    name = "fsrs_v4_5"
    model_type = FSRS4_5
    include_short_term = False
