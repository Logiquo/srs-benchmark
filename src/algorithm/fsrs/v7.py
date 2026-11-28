from __future__ import annotations

import math

import numpy as np
import torch
from numba import njit
from torch import Tensor

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

from .base import FSRSBase, FSRSScheduler, recency_weights
from .v7_penalty import fsrs7_interval_growth_penalty

PENALTY_W_1 = 0.5
PENALTY_W_2 = 0.0015
PENALTY_W_L2 = 0.3333

_CLIP_LO = (
    0.0001, 0.0001, 0.0001, 0.0001, 1.0, 0.001, 0.1, 0.0, 0.0, 0.3, 0.01,
    0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.001, 0.001, 0.0, 0.0, 1.0, 0.01,
    0.01, 0.2, 0.5, 0.01, 0.1, 0.0, 0.1, 0.0, 0.0, 0.0,
)
_CLIP_HI = (
    50.0, 100.0, 100.0, 100.0, 10.0, 4.0, 4.0, 4.0, 1.2, 3.0, 1.5, 1.0, 3.5,
    1.0, 7.0, 4.0, 2.0, 6.0, 1.5, 1.0, 5.0, 1.0, 7.0, 0.25, 0.95, 0.85, 0.99,
    1.0, 1.0, 0.9, 1.1, 1.0, 0.6, 0.6,
)
_MIN_INTERVAL = 1 / 86400
_LONG_SCALE = 16.0
_LOG_MIN_INTERVAL = math.log(_MIN_INTERVAL)


@torch.compile(dynamic=True)
def _step_compiled(
    w: Tensor, review: Tensor, state: Tensor, s_min: float, s_max: float
) -> Tensor:
    elapsed, rating = review.unbind(dim=1)
    is_first = (state == 0).all(dim=1)
    init_s = w[rating.long().clamp(1, 4) - 1]
    init_d = (w[4] - torch.exp(w[5] * (rating - 1)) + 1).clamp(1.0, 10.0)

    s, s_short, d = state.unbind(dim=1)
    s = s.clamp(s_min, s_max)
    s_short = s_short.clamp(s_min, s_max)
    d = d.clamp(1.0, 10.0)

    t = elapsed.clamp(min=0.0)
    decay1 = -(w[23] * s_short.pow(w[33] - 0.3)).clamp(0.01, 0.95)
    factor1 = (w[25].log() * decay1.pow(-1.0)).clamp(max=60.0).exp() - 1.0
    r1 = (t / s_short * factor1 + 1.0).pow(decay1)

    decay2 = -w[24].clamp(0.01, 0.95)
    factor2 = w[26].pow(decay2.pow(-1.0)) - 1.0
    d_timescale = ((d - 5.0) * (w[32] - 0.3)).exp()
    r2 = _long_component_recall(t / s, decay2, factor2 / _LONG_SCALE, d_timescale)

    weight1 = w[27] * s_short.pow(-w[29])
    weight2 = w[28] * s.pow(w[30]) * ((d - 5.0) * (w[31] - 0.5)).exp()
    retention = (weight1 * r1 + weight2 * r2) / (weight1 + weight2) * (1.0 - 2e-5) + 1e-5

    ones = torch.ones_like(s)
    hard_l = torch.where(rating == 2, w[13], ones)
    easy_l = torch.where(rating == 4, w[14], ones)
    pls_l = torch.minimum(
        s, w[10] * ((s + 1.0).pow(w[11]) - 1.0) * ((1.0 - retention) * w[12]).exp()
    )
    sinc_l = (
        (w[7] - 1.5).exp()
        * (11.0 - d)
        * s.pow(-w[8])
        * (((1.0 - retention) * w[9]).exp() - 1.0)
        * hard_l * easy_l + 1.0
    )
    new_s = torch.where(rating > 1, torch.maximum(pls_l, s * sinc_l), pls_l)

    hard_s = torch.where(rating == 2, w[21], ones)
    easy_s = torch.where(rating == 4, w[22], ones)
    pls_s = torch.minimum(
        s_short, w[18] * ((s_short + 1.0).pow(w[19]) - 1.0) * ((1.0 - r1) * w[20]).exp()
    )
    sinc_s = (
        (w[15] - 1.5).exp()
        * (11.0 - d)
        * s_short.pow(-w[16])
        * (((1.0 - r1) * w[17]).exp() - 1.0)
        * hard_s * easy_s + 1.0
    )
    new_s_short = torch.where(rating > 1, torch.maximum(pls_s, s_short * sinc_s), pls_s)
    new_s_short = torch.where(rating == 1, torch.minimum(new_s_short, 0.8 * new_s), new_s_short)

    delta_d = -w[6] * (rating - 3)
    delta_d = torch.where(rating == 1, delta_d * (retention + 0.1), delta_d)
    new_d = d + delta_d * (10 - d) / 9
    init_d4 = w[4] - torch.exp(w[5] * 3.0) + 1
    new_d = (0.01 * init_d4 + 0.99 * new_d).clamp(1.0, 10.0)

    s = torch.where(is_first, init_s, new_s).clamp(s_min, s_max)
    s_short = torch.where(is_first, 0.8 * init_s, new_s_short).clamp(s_min, s_max)
    d = torch.where(is_first, init_d, new_d).clamp(1.0, 10.0)
    return torch.stack((s, s_short, d), dim=1)


@njit(cache=True)
def _interval_nb(w: np.ndarray, state: np.ndarray, target: float, s_max: float) -> np.ndarray:
    n = state.shape[0]
    out = np.empty(n, dtype=np.float32)
    w23, w24, w25, w26 = float(w[23]), float(w[24]), float(w[25]), float(w[26])
    w27, w28, w29, w30 = float(w[27]), float(w[28]), float(w[29]), float(w[30])
    w31, w32, w33 = float(w[31]), float(w[32]), float(w[33])
    log_w25 = math.log(w25)
    log_max = math.log(s_max)
    decay2 = -min(max(w24, 0.01), 0.95)
    factor2 = w26 ** (1.0 / decay2) - 1.0
    target_adj = (target - 1e-5) / (1.0 - 2e-5)
    for i in range(n):
        s = float(state[i, 0])
        ss = float(state[i, 1])
        d = float(state[i, 2])
        decay1 = -min(max(w23 * (ss ** (w33 - 0.3)), 0.01), 0.95)
        factor1 = math.exp(min(log_w25 / decay1, 60.0)) - 1.0
        d_timescale = math.exp((d - 5.0) * (w32 - 0.3))
        weight1 = w27 * (ss ** (-w29))
        weight2 = w28 * (s ** w30) * math.exp((d - 5.0) * (w31 - 0.5))
        weight_sum = weight1 + weight2
        a1 = factor1 / ss
        a2 = factor2 * d_timescale / s
        lo = _LOG_MIN_INTERVAL
        hi = log_max
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            t = math.exp(mid)
            r1 = (t * a1 + 1.0) ** decay1
            r2 = (t * a2 + 1.0) ** decay2
            if (weight1 * r1 + weight2 * r2) / weight_sum > target_adj:
                lo = mid
            else:
                hi = mid
        if hi == log_max:
            out[i] = s_max
        elif lo == _LOG_MIN_INTERVAL:
            out[i] = _MIN_INTERVAL
        else:
            out[i] = math.exp(0.5 * (lo + hi))
    return out


def _long_component_recall(
    t_over_s: Tensor, decay: Tensor, scaled_factor: Tensor, d_timescale: Tensor
) -> Tensor:
    # Undo the power-of-two scaling before exponentiation wherever the inner term fits.
    inner = t_over_s * scaled_factor * d_timescale + 1.0 / _LONG_SCALE
    scale = torch.where(inner <= torch.finfo(inner.dtype).max / _LONG_SCALE, _LONG_SCALE, 1.0)
    return (inner * scale).pow(decay) * (_LONG_SCALE / scale).pow(decay)


class FSRS7(FSRSBase):
    state_size = 3
    _prior: Tensor
    _l2_sigma: Tensor
    _clip_lo: Tensor
    _clip_hi: Tensor
    n_epoch = 9
    batch_size = 512
    lr = 0.0118
    betas = (0.70, 0.98)
    init_w = (
        0.1104, 2.2395, 3.9221, 11.7841, 6.1686, 0.6457, 3.6807, 1.9795, 0.0, 1.3826,
        0.7024, 0.5999, 0.8146, 0.6398, 1.0, 1.3207, 0.6707, 3.8668, 0.4416, 0.0934,
        1.8631, 0.6162, 1.0869, 0.1567, 0.0801, 0.2421, 0.9464, 0.1433, 0.7145, 0.0,
        0.5667, 0.3734, 0.5333, 0.3048,
    )

    def __init__(self, mode: Mode, *, sched_penalties: bool = False) -> None:
        super().__init__(mode)
        self.s_min = 0.0001
        self.sched_penalties = sched_penalties
        self.register_buffer("_prior", self.w.detach().clone(), persistent=False)
        self.register_buffer("_l2_sigma", self.w.new_tensor((
            9999.0, 9999.0, 9999.0, 9999.0, 0.523, 0.2528, 0.4329, 0.2966, 0.2139,
            0.2889, 0.1862, 0.175, 0.3812, 0.3013, 0.9104, 0.3234, 0.2448, 0.3273,
            0.1842, 0.1735, 0.4608, 0.311, 0.864, 0.0418, 0.2596, 0.0798, 0.0682,
            0.1282, 0.1397, 0.1407, 0.1489, 0.2, 0.15, 0.15,
        )), persistent=False)
        self.register_buffer("_clip_lo", self.w.new_tensor(_CLIP_LO), persistent=False)
        self.register_buffer("_clip_hi", self.w.new_tensor(_CLIP_HI), persistent=False)

    @staticmethod
    def recency_weights(
        size: int, *, floor: float = 0.0667, power: float = 11.25, endpoint: bool = False
    ) -> np.ndarray:
        return recency_weights(size, floor=floor, power=power, endpoint=endpoint)

    @torch.no_grad()
    def clipper(self) -> None:
        self.w.clamp_(self._clip_lo, self._clip_hi)
        self.w[:4].copy_(self.w[:4].cummax(dim=0).values)
        self.w[26].copy_(torch.maximum(self.w[26], self.w[25]))

    def _short_curve_terms(self, s_short: Tensor) -> tuple[Tensor, Tensor]:
        decay = -(self.w[23] * s_short.pow(self.w[33] - 0.3)).clamp(0.01, 0.95)
        factor = (self.w[25].log() * decay.pow(-1.0)).clamp(max=60.0).exp() - 1.0
        return decay, factor

    def short_component_recall(self, t: Tensor, s_short: Tensor) -> Tensor:
        decay, factor = self._short_curve_terms(s_short)
        return (t.clamp(min=0.0) / s_short * factor + 1.0).pow(decay)

    def _long_curve_terms(self, d: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        decay = -self.w[24].clamp(0.01, 0.95)
        factor = self.w[26].pow(decay.pow(-1.0)) - 1.0
        d_timescale = ((d - 5.0) * (self.w[32] - 0.3)).exp()
        return decay, factor / _LONG_SCALE, d_timescale

    def _curve_weights(self, s: Tensor, s_short: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
        weight1 = self.w[27] * s_short.pow(-self.w[29])
        weight2 = self.w[28] * s.pow(self.w[30]) * ((d - 5.0) * (self.w[31] - 0.5)).exp()
        return weight1, weight2

    def forgetting_curve(self, t: Tensor, s: Tensor, s_short: Tensor, d: Tensor) -> Tensor:
        t = t.clamp(min=0.0)
        r1 = self.short_component_recall(t, s_short)
        decay, scaled_factor, d_timescale = self._long_curve_terms(d)
        r2 = _long_component_recall(t / s, decay, scaled_factor, d_timescale)
        weight1, weight2 = self._curve_weights(s, s_short, d)
        retention = (weight1 * r1 + weight2 * r2) / (weight1 + weight2)
        return retention * (1.0 - 2e-5) + 1e-5

    def init_d(self, rating: int | Tensor) -> Tensor:
        return self.w[4] - torch.exp(self.w[5] * (rating - 1)) + 1

    def mean_reversion(self, init: Tensor, current: Tensor) -> Tensor:
        return 0.01 * init + 0.99 * current

    def next_difficulty(self, last_d: Tensor, rating: Tensor, retention: Tensor) -> Tensor:
        delta_d = -self.w[6] * (rating - 3)
        delta_d = torch.where(rating == 1, delta_d * (retention + 0.1), delta_d)
        new_d = last_d + delta_d * (10 - last_d) / 9
        return self.mean_reversion(self.init_d(4), new_d).clamp(1.0, 10.0)

    def next_stability(
        self, last_s: Tensor, last_d: Tensor, r: Tensor, rating: Tensor, start: int
    ) -> Tensor:
        w = self.w
        ones = torch.ones_like(last_s)
        hard_penalty = torch.where(rating == 2, w[start + 6], ones)
        easy_bonus = torch.where(rating == 4, w[start + 7], ones)
        new_s_fail = (
            w[start + 3]
            * ((last_s + 1.0).pow(w[start + 4]) - 1.0)
            * ((1.0 - r) * w[start + 5]).exp()
        )
        pls = torch.minimum(last_s, new_s_fail)
        sinc = (
            (w[start] - 1.5).exp()
            * (11.0 - last_d)
            * last_s.pow(-w[start + 1])
            * (((1.0 - r) * w[start + 2]).exp() - 1.0)
            * hard_penalty * easy_bonus + 1.0
        )
        return torch.where(rating > 1, torch.maximum(pls, last_s * sinc), pls)

    def step(self, review: Tensor, state: Tensor) -> Tensor:
        return _step_compiled(self.w, review, state, self.s_min, self.s_max)

    def recall(self, elapsed: Tensor, state: Tensor) -> Tensor:
        return self.forgetting_curve(elapsed, *state.unbind(dim=1))

    @torch.no_grad()
    def interval(self, state: Tensor, target: float) -> Tensor:
        ivl = _interval_nb(
            self.w.detach().cpu().numpy(), state.detach().cpu().numpy(), target, self.s_max
        )
        return torch.from_numpy(ivl).to(state.device)

    def penalty(self, batch_size: int) -> Tensor:
        p1, p2 = fsrs7_interval_growth_penalty(self) if self.sched_penalties else (0.0, 0.0)
        l2 = ((self.w - self._prior).square() / self._l2_sigma.square()).sum()
        return (PENALTY_W_1 * p1 + PENALTY_W_2 * p2 + PENALTY_W_L2 * l2) * batch_size


@register_scheduler("fsrs_v7")
class FSRSv7(FSRSScheduler):
    name = "fsrs_v7"
    model_type = FSRS7
    sched_penalties = False
    input_mode: Mode = "sec"

    def _build_model(self, mode: Mode) -> FSRS7:
        return FSRS7(mode, sched_penalties=self.sched_penalties).to(self.device)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        # Official FSRS-7 runs on fractional second-level intervals (--short --secs),
        # while the (day) variants match JSchoreels/anki's include_same_day=false day-input mode.
        return super().predict_user(user, target_drs, self.input_mode)


@register_scheduler("fsrs_v7_default")
class FSRSv7Default(FSRSv7):
    name = "fsrs_v7_default"

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__(device, default_only=True)


@register_scheduler("fsrs_v7_recency")
class FSRSv7Recency(FSRSv7):
    name = "fsrs_v7_recency"

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__(device, use_recency_weighting=True)


@register_scheduler("fsrs_v7_sched_penalties")
class FSRSv7SchedPenalties(FSRSv7):
    name = "fsrs_v7_sched_penalties"
    sched_penalties = True


@register_scheduler("fsrs_v7_recency_sched_penalties")
class FSRSv7RecencySchedPenalties(FSRSv7Recency):
    name = "fsrs_v7_recency_sched_penalties"
    sched_penalties = True


def _register_day_variant(base: type[FSRSv7]) -> None:
    day_name = f"{base.name}(day)"
    cls = type(
        f"{base.__name__}Day",
        (base,),
        {
            "name": day_name,
            "supported_modes": ("day",),
            "input_mode": "day",
        },
    )
    register_scheduler(day_name)(cls)


for _base in (
    FSRSv7,
    FSRSv7Default,
    FSRSv7Recency,
    FSRSv7SchedPenalties,
    FSRSv7RecencySchedPenalties,
):
    _register_day_variant(_base)
