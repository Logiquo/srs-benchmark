from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from numba import njit
from torch import Tensor

if TYPE_CHECKING:
    from .v7 import FSRS7

_MIN_T = 1 / 86400
_MAX_T = 36500.0
_LOG_MIN_T = math.log(_MIN_T)
_LOG_MAX_T = math.log(_MAX_T)
_INV_SHORT_INTERVAL = 86400 / 600


@njit(cache=True)
def _newton_roots_nb(w: np.ndarray, target: float, n_reviews: int, n_newton: int, s_min: float) -> np.ndarray:
    """Compute the 10-step Good trajectory's detached Newton roots in pure float64."""
    roots = np.empty(n_reviews, dtype=np.float32)
    s = float(w[2])
    ss = 0.8 * s
    d = min(max(float(w[4]) - math.exp(float(w[5]) * 2.0) + 1.0, 1.0), 10.0)
    init_d4 = float(w[4]) - math.exp(float(w[5]) * 3.0) + 1.0
    w7, w8, w9, w10, w11, w12 = float(w[7]), float(w[8]), float(w[9]), float(w[10]), float(w[11]), float(w[12])
    w15, w16, w17, w18, w19, w20 = float(w[15]), float(w[16]), float(w[17]), float(w[18]), float(w[19]), float(w[20])
    w23, w24, w25, w26 = float(w[23]), float(w[24]), float(w[25]), float(w[26])
    w27, w28, w29, w30 = float(w[27]), float(w[28]), float(w[29]), float(w[30])
    w31, w32, w33 = float(w[31]), float(w[32]), float(w[33])
    log_w25 = math.log(w25)
    decay2 = -min(max(w24, 0.01), 0.95)
    factor2 = w26 ** (1.0 / decay2) - 1.0
    exp_w7 = math.exp(w7 - 1.5)
    exp_w15 = math.exp(w15 - 1.5)

    for step in range(n_reviews):
        decay1 = -min(max(w23 * (ss ** (w33 - 0.3)), 0.01), 0.95)
        factor1 = math.exp(min(log_w25 / decay1, 60.0)) - 1.0
        a1 = factor1 / ss
        d_ts = math.exp((d - 5.0) * (w32 - 0.3))
        a2 = factor2 * d_ts / s
        weight1 = w27 * (ss ** (-w29))
        weight2 = w28 * (s ** w30) * math.exp((d - 5.0) * (w31 - 0.5))
        weight_sum = weight1 + weight2

        u = math.log(s)
        for _ in range(n_newton):
            u = min(max(u, _LOG_MIN_T), _LOG_MAX_T)
            t = min(max(math.exp(u), _MIN_T), _MAX_T)
            i1 = a1 * t + 1.0
            i2 = a2 * t + 1.0
            r1 = i1 ** decay1
            r2 = i2 ** decay2
            ret = (weight1 * r1 + weight2 * r2) / weight_sum
            dr1 = decay1 * (i1 ** (decay1 - 1.0)) * a1
            dr2 = decay2 * (i2 ** (decay2 - 1.0)) * a2
            deriv = (weight1 * dr1 + weight2 * dr2) / weight_sum
            u -= (ret - target) / min(deriv * t, -1e-12)

        u = min(max(u, _LOG_MIN_T), _LOG_MAX_T)
        t_star = min(max(math.exp(u), _MIN_T), _MAX_T)
        roots[step] = t_star

        r1_s = (t_star * a1 + 1.0) ** decay1
        r2_s = (t_star * a2 + 1.0) ** decay2
        ret_s = (weight1 * r1_s + weight2 * r2_s) / weight_sum * (1.0 - 2e-5) + 1e-5

        pls_l = min(s, w10 * ((s + 1.0) ** w11 - 1.0) * math.exp((1.0 - ret_s) * w12))
        sinc_l = exp_w7 * (11.0 - d) * (s ** (-w8)) * (math.exp((1.0 - ret_s) * w9) - 1.0) + 1.0
        s = min(max(max(pls_l, s * sinc_l), s_min), _MAX_T)

        pls_s = min(ss, w18 * ((ss + 1.0) ** w19 - 1.0) * math.exp((1.0 - r1_s) * w20))
        sinc_s = exp_w15 * (11.0 - d) * (ss ** (-w16)) * (math.exp((1.0 - r1_s) * w17) - 1.0) + 1.0
        ss = min(max(max(pls_s, ss * sinc_s), s_min), _MAX_T)
        d = min(max(0.01 * init_d4 + 0.99 * d, 1.0), 10.0)
    return roots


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


@torch.compile
def _penalty_step_compiled(
    w: Tensor,
    t_star: Tensor,
    s: Tensor,
    s_short: Tensor,
    d: Tensor,
    target_t: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    retention, derivative = _curve_and_derivative(t_star, s, s_short, d, w)
    df_du = (derivative * t_star).detach().clamp(max=-1e-9)
    t = (t_star.log() - (retention - target_t) / df_du).clamp(_LOG_MIN_T, _LOG_MAX_T).exp()

    t_pos = t.clamp(min=0.0)
    decay1 = -(w[23] * s_short.pow(w[33] - 0.3)).clamp(0.01, 0.95)
    factor1 = (w[25].log() * decay1.pow(-1.0)).clamp(max=60.0).exp() - 1.0
    r1 = (t_pos / s_short * factor1 + 1.0).pow(decay1)
    decay2 = -w[24].clamp(0.01, 0.95)
    factor2 = w[26].pow(decay2.pow(-1.0)) - 1.0
    d_timescale = ((d - 5.0) * (w[32] - 0.3)).exp()
    r2 = (t_pos / s * factor2 * d_timescale + 1.0).pow(decay2)
    weight1 = w[27] * s_short.pow(-w[29])
    weight2 = w[28] * s.pow(w[30]) * ((d - 5.0) * (w[31] - 0.5)).exp()
    ret = (weight1 * r1 + weight2 * r2) / (weight1 + weight2) * (1.0 - 2e-5) + 1e-5

    pls_l = torch.minimum(
        s, w[10] * ((s + 1.0).pow(w[11]) - 1.0) * ((1.0 - ret) * w[12]).exp()
    )
    sinc_l = (
        (w[7] - 1.5).exp()
        * (11.0 - d)
        * s.pow(-w[8])
        * (((1.0 - ret) * w[9]).exp() - 1.0)
        + 1.0
    )
    new_s = torch.maximum(pls_l, s * sinc_l).clamp(0.0001, _MAX_T)

    pls_s = torch.minimum(
        s_short, w[18] * ((s_short + 1.0).pow(w[19]) - 1.0) * ((1.0 - r1) * w[20]).exp()
    )
    sinc_s = (
        (w[15] - 1.5).exp()
        * (11.0 - d)
        * s_short.pow(-w[16])
        * (((1.0 - r1) * w[17]).exp() - 1.0)
        + 1.0
    )
    new_s_short = torch.maximum(pls_s, s_short * sinc_s).clamp(0.0001, _MAX_T)
    init_d4 = w[4] - (w[5] * 3.0).exp() + 1.0
    new_d = (0.01 * init_d4 + 0.99 * d).clamp(1.0, 10.0)
    return t, new_s, new_s_short, new_d


def _good_intervals_fast(
    w: Tensor, w_np: np.ndarray, target: float, n_reviews: int, n_newton: int
) -> Tensor:
    roots = torch.from_numpy(_newton_roots_nb(w_np, target, n_reviews, n_newton, 0.0001)).to(w.device)
    target_t = w.new_tensor(target)
    s = w[2]
    s_short = 0.8 * s
    d = (w[4] - (w[5] * 2.0).exp() + 1.0).clamp(1.0, 10.0)
    intervals = []
    for k in range(n_reviews):
        t, s, s_short, d = _penalty_step_compiled(w, roots[k], s, s_short, d, target_t)
        intervals.append(t)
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
    w = model.w
    zero = w.new_zeros(())
    if model.s_min == 0.0001:
        w_np = w.detach().cpu().numpy()
        intervals = _good_intervals_fast(w, w_np, target_dr, n_reviews, n_newton)
        ratios = intervals[1:] / intervals[:-1]
        long = intervals[:-1].detach() >= 1.0
        penalty_1 = ratios[long].max().square() if long.any() else zero

        penalties = []
        for target in target_drs:
            intervals = _good_intervals_fast(w, w_np, target, n_reviews, n_newton)
            short = intervals.detach() < 1.0
            if short.any():
                avg_t = intervals[short].mean().clamp(min=_MIN_T)
                penalties.append((1.0 / avg_t).clamp(min=_INV_SHORT_INTERVAL) - _INV_SHORT_INTERVAL)
        penalty_2 = torch.stack(penalties).mean() if penalties else zero
        return penalty_1, penalty_2

    curve_w = w[23:].detach().tolist()
    intervals = _good_intervals(model, curve_w, target_dr, n_reviews, n_newton)
    ratios = intervals[1:] / intervals[:-1]
    long = intervals[:-1].detach() >= 1.0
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
