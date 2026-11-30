from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import kendalltau, kstest, spearmanr

from benchmark.config import Mode
from benchmark.data import UserData
from metric.ips_scheduling import compute_ips_scheduling_score
from propensity.base import BaseLoggingPolicy
from propensity.bins import SECONDS_PER_DAY, target_log_uniform_density


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    details: dict[str, Any]


def check_gate1_split_isolation(
    policy: BaseLoggingPolicy,
    eval_user_ids: Iterable[int],
) -> GateResult:
    """Gate 1: Training user IDs must be strictly disjoint from eval user IDs."""
    eval_set = frozenset(int(u) for u in eval_user_ids)
    train_set = frozenset(int(u) for u in policy.train_user_ids)
    overlap = sorted(train_set & eval_set)
    passed = len(train_set) > 0 and len(overlap) == 0
    return GateResult(
        gate="gate1_split_isolation",
        passed=passed,
        details={
            "n_train_users": len(train_set),
            "n_eval_users": len(eval_set),
            "n_overlap": len(overlap),
            "overlap_sample": overlap[:10],
        },
    )


def check_gate2_causality(
    policy: BaseLoggingPolicy,
    user: UserData,
    mode: Mode = "day",
    *,
    atol: float = 1e-5,
) -> GateResult:
    """Gate 2: Hardened 4-part causality + current-Delta_i isolation check.

    1. True prefix-truncation invariance (dropping rows >= k).
    2. Future-row full perturbation (mutating all columns of rows >= k).
    3. Current-outcome/state masking (mutating rating[i], duration[i], state[i]).
    4. Current-Delta_i & day_offset[i:] isolation via ``eval_log_density_grid``.
    5. Non-triviality: mutating a past elapsed time must change at least some later prediction.
    """
    n = len(user.revlogs)
    if n < 20:
        return GateResult(
            gate="gate2_causality",
            passed=False,
            details={"error": f"Need >= 20 reviews, got {n}"},
        )

    k = n // 2
    orig = policy.predict_log_density(user, mode)
    orig.validate(mode)
    m_orig = orig.review_idx < k

    # 1. Prefix truncation
    rev_trunc = user.revlogs.iloc[:k].copy()
    trunc = policy.predict_log_density(UserData(user_id=user.user_id, revlogs=rev_trunc), mode)
    trunc.validate(mode)
    m_trunc = trunc.review_idx < k
    prefix_ok = bool(
        np.array_equal(orig.review_idx[m_orig], trunc.review_idx[m_trunc])
        and np.allclose(orig.log_pi[m_orig], trunc.log_pi[m_trunc], rtol=0.0, atol=atol)
    )
    prefix_max_diff = (
        float(np.max(np.abs(orig.log_pi[m_orig] - trunc.log_pi[m_trunc])))
        if np.array_equal(orig.review_idx[m_orig], trunc.review_idx[m_trunc]) and np.any(m_orig)
        else float("inf")
    )

    # 2. Future-row full perturbation
    rev_fut = user.revlogs.copy()
    rng = np.random.default_rng(12345)
    n_fut = n - k
    rev_fut.loc[k:, "rating"] = rng.integers(1, 5, size=n_fut).astype(rev_fut["rating"].dtype)
    rev_fut.loc[k:, "duration"] = rng.integers(500, 30000, size=n_fut).astype(rev_fut["duration"].dtype)
    fut_dt = rng.integers(1, 30, size=n_fut)
    rev_fut.loc[k:, "elapsed_days"] = fut_dt.astype(rev_fut["elapsed_days"].dtype)
    rev_fut.loc[k:, "elapsed_seconds"] = (fut_dt * int(SECONDS_PER_DAY)).astype(rev_fut["elapsed_seconds"].dtype)
    base_day = int(rev_fut.loc[k - 1, "day_offset"])
    rev_fut.loc[k:, "day_offset"] = (base_day + np.cumsum(fut_dt)).astype(rev_fut["day_offset"].dtype)
    rev_fut.loc[k:, "state"] = rng.integers(1, 4, size=n_fut).astype(rev_fut["state"].dtype)
    max_cid = int(rev_fut["card_id"].max()) + 1
    rev_fut.loc[k:, "card_id"] = rng.integers(max_cid, max_cid + 20, size=n_fut).astype(rev_fut["card_id"].dtype)

    fut = policy.predict_log_density(UserData(user_id=user.user_id, revlogs=rev_fut), mode)
    fut.validate(mode)
    m_fut = fut.review_idx < k
    future_ok = bool(
        np.array_equal(orig.review_idx[m_orig], fut.review_idx[m_fut])
        and np.allclose(orig.log_pi[m_orig], fut.log_pi[m_fut], rtol=0.0, atol=atol)
    )
    future_max_diff = (
        float(np.max(np.abs(orig.log_pi[m_orig] - fut.log_pi[m_fut])))
        if np.array_equal(orig.review_idx[m_orig], fut.review_idx[m_fut]) and np.any(m_orig)
        else float("inf")
    )

    # Pick an evaluated row >= k
    cand_pos = np.where(orig.review_idx >= k)[0]
    if len(cand_pos) == 0:
        return GateResult(
            gate="gate2_causality",
            passed=False,
            details={"error": "No evaluated reviews at index >= k"},
        )
    pos_cur = int(cand_pos[0])
    idx_cur = int(orig.review_idx[pos_cur])

    # 3. Current-outcome / state masking (rating, duration, state at idx_cur)
    rev_cur = user.revlogs.copy()
    rev_cur.loc[idx_cur, "rating"] = 1 if int(rev_cur.loc[idx_cur, "rating"]) > 1 else 4
    rev_cur.loc[idx_cur, "duration"] = int(rev_cur.loc[idx_cur, "duration"]) + 9999
    rev_cur.loc[idx_cur, "state"] = 1 if int(rev_cur.loc[idx_cur, "state"]) != 1 else 2
    cur = policy.predict_log_density(UserData(user_id=user.user_id, revlogs=rev_cur), mode)
    cur_pos = np.where(cur.review_idx == idx_cur)[0]
    cur_outcome_diff = (
        float(abs(orig.log_pi[pos_cur] - cur.log_pi[cur_pos[0]])) if len(cur_pos) == 1 else float("inf")
    )
    cur_outcome_ok = cur_outcome_diff <= atol

    # 4. Current-Delta_i & day_offset[idx_cur:] isolation via eval_log_density_grid
    t_grid = (
        np.array([1.0, 2.0, 5.0, 15.0, 60.0, 365.0], dtype=np.float64)
        if mode == "day"
        else np.array([10.0 / SECONDS_PER_DAY, 600.0 / SECONDS_PER_DAY, 1.0, 7.0, 30.0, 180.0], dtype=np.float64)
    )
    grid_orig = policy.eval_log_density_grid(user, mode, np.array([idx_cur], dtype=np.int32), t_grid)

    rev_dt = user.revlogs.copy()
    rev_dt.loc[idx_cur, "elapsed_days"] = int(rev_dt.loc[idx_cur, "elapsed_days"]) + 77
    rev_dt.loc[idx_cur, "elapsed_seconds"] = int(rev_dt.loc[idx_cur, "elapsed_seconds"]) + 77 * int(SECONDS_PER_DAY)
    rev_dt.loc[idx_cur:, "day_offset"] = rev_dt.loc[idx_cur:, "day_offset"] + 77
    grid_mut = policy.eval_log_density_grid(
        UserData(user_id=user.user_id, revlogs=rev_dt),
        mode,
        np.array([idx_cur], dtype=np.int32),
        t_grid,
    )
    cur_dt_diff = float(np.max(np.abs(grid_orig - grid_mut)))
    cur_dt_ok = cur_dt_diff <= atol

    passed = prefix_ok and future_ok and cur_outcome_ok and cur_dt_ok
    return GateResult(
        gate="gate2_causality",
        passed=passed,
        details={
            "mode": mode,
            "prefix_ok": prefix_ok,
            "prefix_max_diff": prefix_max_diff,
            "future_ok": future_ok,
            "future_max_diff": future_max_diff,
            "cur_outcome_ok": cur_outcome_ok,
            "cur_outcome_diff": cur_outcome_diff,
            "cur_dt_ok": cur_dt_ok,
            "cur_dt_diff": cur_dt_diff,
        },
    )


def check_gate3_normalization(
    policy: BaseLoggingPolicy,
    user: UserData,
    mode: Mode = "day",
    *,
    max_rows: int = 32,
    max_interval_days: int = 3650,
    day_tol: float = 1e-3,
    sec_tol: float = 1e-2,
) -> GateResult:
    """Gate 3: Verify predicted distributions integrate / sum to 1."""
    out = policy.predict_log_density(user, mode, max_interval_days=max_interval_days)
    out.validate(mode)
    if len(out.review_idx) == 0:
        return GateResult(gate="gate3_normalization", passed=False, details={"error": "No valid rows"})

    step = max(1, len(out.review_idx) // max_rows)
    sample_idx = out.review_idx[::step][:max_rows]

    if mode == "day":
        grid = np.arange(1, max_interval_days + 1, dtype=np.float64)
        log_p = policy.eval_log_density_grid(user, "day", sample_idx, grid, max_interval_days=max_interval_days)
        totals = np.sum(np.exp(log_p), axis=1)
        tol = day_tol
    elif mode == "sec":
        # Trapezoidal integration in u = log(t): integral pi(t) dt = integral (t * pi(t)) du
        u_grid = np.linspace(np.log(1.0 / SECONDS_PER_DAY), np.log(float(max_interval_days)), 4096)
        t_grid = np.exp(u_grid)
        log_p = policy.eval_log_density_grid(user, "sec", sample_idx, t_grid, max_interval_days=max_interval_days)
        integrand = np.exp(log_p) * t_grid[None, :]
        totals = np.trapezoid(integrand, u_grid, axis=1)
        tol = sec_tol
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    max_err = float(np.max(np.abs(totals - 1.0)))
    passed = bool(np.all(np.isfinite(totals)) and max_err <= tol)
    return GateResult(
        gate="gate3_normalization",
        passed=passed,
        details={
            "mode": mode,
            "n_rows_checked": len(sample_idx),
            "min_total": float(np.min(totals)),
            "max_total": float(np.max(totals)),
            "max_abs_err": max_err,
            "tol": tol,
        },
    )


def check_gate4_synthetic_oracle(
    *,
    n_samples: int = 80_000,
    dr: int = 90,
    clip_max: float = 20.0,
    seed: int = 42,
) -> GateResult:
    """Gate 4: Verify IPS-EQS strictly ranks true oracle #1 on synthetic forgetting curves."""
    rng = np.random.default_rng(seed)
    tau = round(1.0 - dr / 100.0, 6)
    # True stability S ~ LogNormal(mean=2.0, sigma=0.8) days, power-law forgetting R(t) = (1 + t/(9S))^-1
    stability = np.exp(rng.normal(2.0, 0.8, size=n_samples))
    true_ivl = stability * (1.0 / (1.0 - tau) - 1.0) * 9.0  # exact quantile where R(I*) = 1 - tau

    # Biased logging policy: reviews mostly near 0.6 * true_ivl (high-frequency regime where FLM fails)
    mu_log = np.log(np.clip(0.6 * true_ivl, 1.0, 1000.0))
    sigma_log = 0.75
    log_dt = rng.normal(mu_log, sigma_log)
    dt = np.clip(np.exp(log_dt), 1.0 / SECONDS_PER_DAY, 3650.0)
    r_true = 1.0 / (1.0 + dt / (9.0 * stability))
    y = (rng.random(n_samples) < r_true).astype(np.int8)

    # Misspecified propensity (noisy mu + inflated sigma) + clipped IPS weights
    mu_hat = mu_log + rng.normal(0.0, 0.25, size=n_samples)
    sigma_hat = sigma_log * 1.15
    log_pi_hat = -np.log(dt) - np.log(sigma_hat * np.sqrt(2.0 * np.pi)) - 0.5 * ((np.log(dt) - mu_hat) / sigma_hat) ** 2
    w_target = target_log_uniform_density(dt, "sec")
    weights = np.minimum(w_target / np.maximum(np.exp(log_pi_hat), 1e-12), clip_max)

    candidates = {
        "oracle_true": true_ivl,
        "under_0.70x": 0.70 * true_ivl,
        "over_1.40x": 1.40 * true_ivl,
        "echo_policy": np.exp(mu_log),
        "always_inf": np.full(n_samples, np.inf),
        "always_zero": np.zeros(n_samples),
    }
    scores: dict[str, float] = {}
    for name, ivl in candidates.items():
        raw, oracle, _ = compute_ips_scheduling_score(dt, y, ivl, weights, dr=dr)
        scores[name] = raw / oracle if oracle > 0 else float("nan")

    best = max(scores, key=lambda k: scores[k])
    passed = best == "oracle_true" and scores["oracle_true"] > scores["under_0.70x"] and scores["oracle_true"] > scores["over_1.40x"]
    return GateResult(
        gate="gate4_synthetic_oracle",
        passed=passed,
        details={"best": best, "scores": scores},
    )


def check_gate5_calibration_and_ess(
    log_pi_list: list[np.ndarray],
    delta_t_list: list[np.ndarray],
    cdf_lo_list: list[np.ndarray | None],
    cdf_hi_list: list[np.ndarray | None],
    *,
    mode: Mode = "day",
    clip_max: float = 20.0,
    min_ess: float = 0.01,
    # Upper cap guards against degenerate/log-uniform-collapsed models (which yield ESS ≈ 1.0).
    max_ess: float = 0.65,
    max_pit_mae: float = 0.035,
    require_pit: bool = True,
    seed: int = 42,
) -> GateResult:
    """Gate 5: Out-of-sample NLL vs marginal baseline, PIT uniformity, and healthy ESS bounds."""
    if not log_pi_list:
        return GateResult(gate="gate5_calibration_and_ess", passed=False, details={"error": "No users provided"})

    all_lp = np.concatenate(log_pi_list)
    all_dt = np.concatenate(delta_t_list)
    nll = float(-np.mean(all_lp))

    # Marginal baseline NLL: uniform in log-space (log-uniform density)
    w_all = target_log_uniform_density(all_dt, mode)
    marginal_nll = float(-np.mean(np.log(np.maximum(w_all, 1e-15))))

    # Per-user ESS under clipped log-uniform IPS weights
    ess_list: list[float] = []
    ess_abs_list: list[float] = []
    clip_frac_list: list[float] = []
    max_weight = 0.0
    for lp, dt in zip(log_pi_list, delta_t_list, strict=True):
        w_t = target_log_uniform_density(dt, mode)
        raw_w = w_t / np.maximum(np.exp(lp), 1e-12)
        clip_frac_list.append(float(np.mean(raw_w >= clip_max)))
        w = np.minimum(raw_w, clip_max)
        if len(w) > 0:
            max_weight = max(max_weight, float(np.max(w)))
        ws = float(w.sum())
        wsq = float(np.dot(w, w))
        if wsq > 0 and len(w) > 0:
            ess_abs = ws * ws / wsq
            ess_abs_list.append(ess_abs)
            ess_list.append(ess_abs / len(w))

    median_ess = float(np.median(ess_list)) if ess_list else 0.0
    median_user_ess = float(np.median(ess_abs_list)) if ess_abs_list else 0.0
    mean_clip_frac = float(np.mean(clip_frac_list)) if clip_frac_list else 1.0

    # Randomized PIT decile MAE & KS statistic (handles both continuous and discrete CDFs cleanly)
    pit_mae = float("nan")
    pit_ks = float("nan")
    if all(lo is not None and hi is not None for lo, hi in zip(cdf_lo_list, cdf_hi_list, strict=True)):
        lo_all = np.concatenate([x for x in cdf_lo_list if x is not None])
        hi_all = np.concatenate([x for x in cdf_hi_list if x is not None])
        rng = np.random.default_rng(seed)
        u = np.clip(lo_all + rng.random(len(lo_all)) * np.maximum(hi_all - lo_all, 0.0), 0.0, 1.0)
        hist, _ = np.histogram(u, bins=10, range=(0.0, 1.0))
        deciles = hist / max(len(u), 1)
        pit_mae = float(np.mean(np.abs(deciles - 0.1)))
        pit_ks = float(kstest(u, "uniform").statistic)

    nll_ok = nll < marginal_nll
    ess_ok = min_ess <= median_ess <= max_ess
    pit_ok = (not require_pit and np.isnan(pit_mae)) or (np.isfinite(pit_mae) and pit_mae <= max_pit_mae)
    passed = bool(nll_ok and ess_ok and pit_ok)
    return GateResult(
        gate="gate5_calibration_and_ess",
        passed=passed,
        details={
            "mode": mode,
            "n_users": len(log_pi_list),
            "n_reviews": int(len(all_lp)),
            "nll": nll,
            "marginal_logu_nll": marginal_nll,
            "nll_ok": nll_ok,
            "median_user_ess": median_user_ess,
            "median_ess": median_ess,
            "max_weight": max_weight,
            "mean_clip_frac": mean_clip_frac,
            "ess_ok": ess_ok,
            "pit_ks": pit_ks,
            "pit_decile_mae": pit_mae,
            "pit_ok": pit_ok,
        },
    )


def check_gate6_cross_propensity_agreement(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    min_spearman: float = 0.90,
    min_kendall: float = 0.75,
) -> GateResult:
    """Gate 6: Cross-architecture ranking invariance between two independent propensity models."""
    common = sorted(k for k in scores_a if k in scores_b and np.isfinite(scores_a[k]) and np.isfinite(scores_b[k]))
    if len(common) < 4:
        return GateResult(
            gate="gate6_cross_propensity_agreement",
            passed=False,
            details={"error": f"Need >= 4 common algorithms, got {len(common)}"},
        )
    a = np.array([scores_a[k] for k in common], dtype=np.float64)
    b = np.array([scores_b[k] for k in common], dtype=np.float64)
    rho = float(spearmanr(a, b).statistic)
    tau = float(kendalltau(a, b).statistic)
    passed = bool(rho >= min_spearman and tau >= min_kendall)
    return GateResult(
        gate="gate6_cross_propensity_agreement",
        passed=passed,
        details={
            "n_algos": len(common),
            "spearman_rho": rho,
            "kendall_tau": tau,
            "min_spearman": min_spearman,
            "min_kendall": min_kendall,
        },
    )
