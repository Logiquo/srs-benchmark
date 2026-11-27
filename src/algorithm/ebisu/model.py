from __future__ import annotations

from math import exp, lgamma, log, log1p

import numpy as np
from numba import njit
from scipy.optimize import root_scalar
from scipy.special import betaln, logsumexp

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

type EbisuModel = tuple[float, float, float]

INITIAL_MODEL: EbisuModel = (0.2, 0.2, 512.0)
SECONDS_PER_DAY = 86400
MIN_ELAPSED = 0.001
MIN_INTERVAL, MAX_INTERVAL = 1 / SECONDS_PER_DAY, 36500.0
LOG_HALF = log(0.5)


@njit(cache=True)
def _betaln_nb(a: float, b: float) -> float:
    return lgamma(a) + lgamma(b) - lgamma(a + b)


@njit(cache=True)
def _log_moment_nb(alpha: float, beta: float, delta: float, success: bool, power: float) -> float:
    shifted = _betaln_nb(alpha + delta + power, beta)
    if success:
        return shifted
    base = _betaln_nb(alpha + power, beta)
    return base + log1p(-exp(shifted - base))


@njit(cache=True)
def _brentq_rebalance(
    alpha: float,
    beta: float,
    delta: float,
    success: bool,
    log_norm: float,
    a: float,
    b: float,
    xtol: float = 1e-14,
) -> float:
    fa = _log_moment_nb(alpha, beta, delta, success, a) - log_norm - LOG_HALF
    fb = _log_moment_nb(alpha, beta, delta, success, b) - log_norm - LOG_HALF
    c, fc = a, fa
    d = e = b - a
    for _ in range(100):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * xtol
        m = 0.5 * (c - b)
        if abs(m) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * m * q - abs(tol * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = m
                e = d
        else:
            d = m
            e = d
        a, fa = b, fb
        if abs(d) > tol:
            b += d
        else:
            b += tol if m > 0.0 else -tol
        fb = _log_moment_nb(alpha, beta, delta, success, b) - log_norm - LOG_HALF
    return b


@njit(cache=True)
def _brentq_interval(
    alpha: float,
    beta: float,
    half_life: float,
    log_norm: float,
    a: float,
    b: float,
    xtol: float = 1e-12,
) -> float:
    fa = _betaln_nb(alpha + a / half_life, beta) - log_norm
    if fa <= 0.0:
        return a
    fb = _betaln_nb(alpha + b / half_life, beta) - log_norm
    if fb >= 0.0:
        return b
    c, fc = a, fa
    d = e = b - a
    for _ in range(100):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * xtol
        m = 0.5 * (c - b)
        if abs(m) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * m * q - abs(tol * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = m
                e = d
        else:
            d = m
            e = d
        a, fa = b, fb
        if abs(d) > tol:
            b += d
        else:
            b += tol if m > 0.0 else -tol
        fb = _betaln_nb(alpha + b / half_life, beta) - log_norm
    return b


@njit(cache=True)
def _predict_user_nb(
    card_codes: np.ndarray,
    deltas: np.ndarray,
    ratings: np.ndarray,
    n_cards: int,
    scale: float,
    day_mode: bool,
    log_targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(card_codes)
    n_drs = len(log_targets)
    n_pred = n - n_cards
    review_idx = np.empty(n_pred, dtype=np.int64)
    p_recall = np.empty(n_pred, dtype=np.float64)
    intervals = np.empty((n_drs, n_pred), dtype=np.float64)

    seen = np.zeros(n_cards, dtype=np.bool_)
    alphas = np.empty(n_cards, dtype=np.float64)
    betas = np.empty(n_cards, dtype=np.float64)
    half_lives = np.empty(n_cards, dtype=np.float64)

    out_pos = 0
    for i in range(n):
        c = int(card_codes[i])
        delta_raw = float(deltas[i])
        elapsed = max(delta_raw / scale, MIN_ELAPSED)

        if not seen[c]:
            seen[c] = True
            alpha, beta, half_life = INITIAL_MODEL
        else:
            alpha = float(alphas[c])
            beta = float(betas[c])
            half_life = float(half_lives[c])
            base_betaln = _betaln_nb(alpha, beta)
            review_idx[out_pos] = i
            p_recall[out_pos] = exp(_betaln_nb(alpha + elapsed / half_life, beta) - base_betaln)
            for k in range(n_drs):
                intervals[k, out_pos] = _brentq_interval(
                    alpha,
                    beta,
                    half_life,
                    base_betaln + float(log_targets[k]),
                    MIN_INTERVAL,
                    MAX_INTERVAL,
                )
            out_pos += 1
            if day_mode and delta_raw == 0.0:
                continue

        # Moment-matched Beta posterior update with half-life rebalancing
        success = int(ratings[i]) > 1
        d_ratio = elapsed / half_life
        log_norm = _log_moment_nb(alpha, beta, d_ratio, success, 0.0)
        upper = 2.0
        while _log_moment_nb(alpha, beta, d_ratio, success, upper) - log_norm - LOG_HALF > 0.0:
            upper *= 2.0
        scale_t = _brentq_rebalance(alpha, beta, d_ratio, success, log_norm, 0.0, upper)
        mean = exp(_log_moment_nb(alpha, beta, d_ratio, success, scale_t) - log_norm)
        m2 = exp(_log_moment_nb(alpha, beta, d_ratio, success, 2.0 * scale_t) - log_norm)
        variance = m2 - mean * mean
        conc = mean * (1.0 - mean) / variance - 1.0
        alphas[c] = mean * conc
        betas[c] = (1.0 - mean) * conc
        half_lives[c] = half_life * scale_t

    return review_idx, p_recall, intervals


def predict_recall(model: EbisuModel, elapsed: float) -> float:
    """Return the mean recall probability at the given elapsed time in days."""
    alpha, beta, half_life = model
    return exp(betaln(alpha + elapsed / half_life, beta) - betaln(alpha, beta))


def update_recall(
    model: EbisuModel, success: bool, elapsed: float, *, rebalance: bool = True
) -> EbisuModel:
    """Match the first two moments of the posterior after one Bernoulli review."""
    alpha, beta, half_life = model
    delta = elapsed / half_life

    def log_moment(power: float) -> float:
        shifted = betaln(alpha + delta + power, beta)
        if success:
            return float(shifted)
        # A failure multiplies the prior density by 1 - p**delta.
        return float(logsumexp([betaln(alpha + power, beta), shifted], b=[1, -1]))

    log_normalizer = log_moment(0.0)
    scale = 1.0
    if rebalance:

        def residual(power: float) -> float:
            return log_moment(power) - log_normalizer - LOG_HALF

        upper = 2.0
        while residual(upper) > 0.0:
            upper *= 2.0
        scale = float(root_scalar(residual, bracket=(0.0, upper), xtol=1e-14).root)

    mean = exp(log_moment(scale) - log_normalizer)
    second_moment = exp(log_moment(2 * scale) - log_normalizer)
    variance = second_moment - mean * mean
    concentration = mean * (1 - mean) / variance - 1
    return mean * concentration, (1 - mean) * concentration, half_life * scale


def recall_interval(model: EbisuModel, target: float) -> float:
    """Invert the mean recall curve within the benchmark's interval bounds."""
    alpha, beta, half_life = model
    log_normalizer = betaln(alpha, beta) + log(target)

    def residual(elapsed: float) -> float:
        return float(betaln(alpha + elapsed / half_life, beta) - log_normalizer)

    if residual(MIN_INTERVAL) <= 0.0:
        return MIN_INTERVAL
    if residual(MAX_INTERVAL) >= 0.0:
        return MAX_INTERVAL
    return float(root_scalar(residual, bracket=(MIN_INTERVAL, MAX_INTERVAL)).root)


@register_scheduler("ebisu_v2")
class EbisuV2Scheduler:
    name = "ebisu_v2"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        frame = user.revlogs
        column, scale = (
            ("elapsed_seconds", float(SECONDS_PER_DAY)) if mode == "sec" else ("elapsed_days", 1.0)
        )
        card_codes, uniques = frame["card_id"].factorize(sort=False)
        deltas = frame[column].to_numpy(dtype=np.float64)
        ratings = frame["rating"].to_numpy(dtype=np.int8)
        log_targets = np.array([log(dr / 100.0) for dr in target_drs], dtype=np.float64)
        review_idx, p_recall, ivl_mat = _predict_user_nb(
            np.asarray(card_codes, dtype=np.int64),
            deltas,
            ratings,
            len(uniques),
            scale,
            mode == "day",
            log_targets,
        )
        return PredictionOutput(
            review_idx,
            p_recall,
            {dr: ivl_mat[k] for k, dr in enumerate(target_drs)},
        )
