from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .v7 import FSRS7

_MIN_T = 1 / 86400
_MAX_T = 36500.0
_LOG_MIN_T = math.log(_MIN_T)
_LOG_MAX_T = math.log(_MAX_T)
_INV_SHORT_INTERVAL = 86400 / 600


def _curve_and_derivative(
    t: Tensor, s: Tensor, s_short: Tensor, d: Tensor, w: Tensor
) -> tuple[Tensor, Tensor]:
    """Raw FSRS-7 retention and its time derivative for fixed memory state."""
    decay1 = -(w[23] * s_short.pow(w[33] - 0.3)).clamp(0.01, 0.95)
    factor1 = (w[25].log() * decay1.pow(-1.0)).clamp(max=60.0).exp() - 1.0
    a1 = factor1 / s_short
    inner1 = (a1 * t + 1.0).clamp(min=1e-9)
    r1 = inner1.pow(decay1)

    decay2 = -w[24].clamp(0.01, 0.95)
    factor2 = w[26].pow(decay2.pow(-1.0)) - 1.0
    d_timescale = ((d - 5.0) * (w[32] - 0.3)).exp()
    a2 = factor2 * d_timescale / s
    inner2 = (a2 * t + 1.0).clamp(min=1e-9)
    r2 = inner2.pow(decay2)

    weight1 = w[27] * s_short.pow(-w[29])
    weight2 = w[28] * s.pow(w[30]) * ((d - 5.0) * (w[31] - 0.5)).exp()
    weight_sum = (weight1 + weight2).clamp(min=1e-9)
    retention = ((weight1 * r1 + weight2 * r2) / weight_sum).clamp(0.0, 1.0)
    dr1_dt = decay1 * inner1.pow(decay1 - 1.0) * a1
    dr2_dt = decay2 * inner2.pow(decay2 - 1.0) * a2
    derivative = ((weight1 * dr1_dt + weight2 * dr2_dt) / weight_sum).clamp(max=0.0)
    return retention, derivative


def _interval_differentiable(
    w: Tensor,
    curve_w: list[float],
    s: Tensor,
    s_short: Tensor,
    d: Tensor,
    target: float,
    n_newton: int,
) -> Tensor:
    s_f, ss_f, d_f = torch.stack((s, s_short, d)).detach().tolist()
    w23, w24, w25, w26, w27, w28, w29, w30, w31, w32, w33 = curve_w
    decay1 = -min(max(w23 * ss_f ** (w33 - 0.3), 0.01), 0.95)
    factor1 = math.exp(min(math.log(w25) / decay1, 60.0)) - 1.0
    a1 = factor1 / ss_f
    decay2 = -min(max(w24, 0.01), 0.95)
    factor2 = w26 ** (1.0 / decay2) - 1.0
    d_timescale = math.exp((d_f - 5.0) * (w32 - 0.3))
    a2 = factor2 * d_timescale / s_f
    weight1 = w27 * ss_f ** (-w29)
    weight2 = w28 * s_f**w30 * math.exp((d_f - 5.0) * (w31 - 0.5))
    weight_sum = weight1 + weight2

    # Solve in log time with detached values to keep the autograd graph shallow.
    u = math.log(s_f)
    for _ in range(n_newton):
        u = max(_LOG_MIN_T, min(u, _LOG_MAX_T))
        t = max(_MIN_T, min(math.exp(u), _MAX_T))
        i1 = a1 * t + 1.0
        i2 = a2 * t + 1.0
        retention = (weight1 * i1**decay1 + weight2 * i2**decay2) / weight_sum
        dr1_dt = decay1 * i1 ** (decay1 - 1.0) * a1
        dr2_dt = decay2 * i2 ** (decay2 - 1.0) * a2
        derivative = (weight1 * dr1_dt + weight2 * dr2_dt) / weight_sum
        u -= (retention - target) / min(derivative * t, -1e-12)

    # One implicit differentiation step restores gradients through the root.
    u = max(_LOG_MIN_T, min(u, _LOG_MAX_T))
    t_star = w.new_tensor(max(_MIN_T, min(math.exp(u), _MAX_T)))
    retention, derivative = _curve_and_derivative(t_star, s, s_short, d, w)
    df_du = (derivative * t_star).detach().clamp(max=-1e-9)
    return (t_star.log() - (retention - target) / df_du).clamp(_LOG_MIN_T, _LOG_MAX_T).exp()


def _good_intervals(
    model: FSRS7, curve_w: list[float], target: float, n_reviews: int, n_newton: int
) -> Tensor:
    w = model.w
    rating = w.new_tensor(3.0)
    s = w[2]
    s_short = 0.8 * s
    d = model.init_d(3).clamp(1.0, 10.0)
    intervals = []
    for _ in range(n_reviews):
        t = _interval_differentiable(w, curve_w, s, s_short, d, target, n_newton)
        intervals.append(t)
        retention = model.forgetting_curve(t, s, s_short, d)
        r1 = model.short_component_recall(t, s_short)
        s = model.next_stability(s, d, retention, rating, 7).clamp(model.s_min, _MAX_T)
        s_short = model.next_stability(s_short, d, r1, rating, 15).clamp(model.s_min, _MAX_T)
        d = model.next_difficulty(d, rating, retention)
    return torch.stack(intervals)


def fsrs7_interval_growth_penalty(
    model: FSRS7,
    *,
    n_reviews: int = 10,
    target_dr: float = 0.90,
    n_newton: int = 7,
    target_drs: tuple[float, ...] = (0.99,),
) -> tuple[Tensor, Tensor]:
    """Penalize rapid interval growth after one day and intervals under ten minutes."""
    curve_w = model.w[23:].detach().tolist()
    intervals = _good_intervals(model, curve_w, target_dr, n_reviews, n_newton)
    ratios = intervals[1:] / intervals[:-1]
    long = intervals[:-1].detach() >= 1.0
    zero = model.w.new_zeros(())
    penalty_1 = ratios[long].max().square() if long.any() else zero

    penalties = []
    for target in target_drs:
        intervals = _good_intervals(model, curve_w, target, n_reviews, n_newton)
        short = intervals.detach() < 1.0
        if short.any():
            avg_t = intervals[short].mean().clamp(min=_MIN_T)
            penalties.append((1.0 / avg_t).clamp(min=_INV_SHORT_INTERVAL) - _INV_SHORT_INTERVAL)
    penalty_2 = torch.stack(penalties).mean() if penalties else zero
    return penalty_1, penalty_2
