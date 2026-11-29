from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from metric.ips_scheduling import compute_ips_scheduling_score
from propensity.bins import SECONDS_PER_DAY, target_log_uniform_density
from propensity.cli import main as propensity_cli_main
from propensity.ensemble import combine_propensity_arrays, fit_stacking_weights, run_ensemble


def _log_normal_log_pdf(t: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return -np.log(t) - np.log(sigma * np.sqrt(2.0 * np.pi)) - 0.5 * ((np.log(t) - mu) / sigma) ** 2


def test_fit_stacking_weights_recovers_mixture_and_kkt() -> None:
    rng = np.random.default_rng(42)
    n = 30_000
    true_weights = np.array([0.55, 0.30, 0.15])
    mus = [0.0, 1.8, 3.6]
    sigmas = [0.5, 0.7, 0.9]

    comp = rng.choice(3, size=n, p=true_weights)
    t = np.exp(rng.normal(np.array(mus)[comp], np.array(sigmas)[comp]))

    lp_mat = np.stack([_log_normal_log_pdf(t, mu, s) for mu, s in zip(mus, sigmas, strict=True)], axis=0)
    alpha, ens_nll = fit_stacking_weights(lp_mat)

    assert alpha.shape == (3,)
    assert np.isclose(alpha.sum(), 1.0, atol=1e-10)
    assert np.all(alpha >= 0.0)
    np.testing.assert_allclose(alpha, true_weights, atol=0.02)

    # Strictly beats every individual model in NLL (Theorem 3)
    member_nlls = -np.mean(lp_mat, axis=1)
    assert ens_nll < float(np.min(member_nlls))

    # KKT stationarity condition: mean(p_m / (alpha @ p)) == 1 for active components
    shift = np.max(lp_mat, axis=0, keepdims=True)
    p = np.exp(lp_mat - shift)
    denom = alpha @ p
    ratios = np.mean(p / denom[None, :], axis=1)
    np.testing.assert_allclose(ratios, 1.0, atol=1e-6)


def test_fit_stacking_weights_min_weight_and_extreme_log_scale() -> None:
    rng = np.random.default_rng(7)
    n = 2_000
    # Model 0 dominates; model 2 is terrible so unconstrained weight would go to ~0
    lp0 = rng.normal(-500.0, 0.2, size=n)
    lp1 = lp0 - 0.5
    lp2 = lp0 - 20.0
    lp_mat = np.stack([lp0, lp1, lp2], axis=0)

    alpha_free, nll_free = fit_stacking_weights(lp_mat, min_weight=0.0)
    assert alpha_free[0] > 0.99
    assert np.isfinite(nll_free)

    alpha_floor, nll_floor = fit_stacking_weights(lp_mat, min_weight=0.05)
    assert np.isclose(alpha_floor.sum(), 1.0, atol=1e-10)
    assert np.all(alpha_floor >= 0.05 - 1e-12)
    assert alpha_floor[0] > 0.85
    assert nll_floor >= nll_free - 1e-10


def test_defensive_ips_harmonic_dominance_and_variance_reduction() -> None:
    rng = np.random.default_rng(123)
    n = 20_000
    t = np.clip(np.exp(rng.normal(1.5, 1.0, size=n)), 1.0 / SECONDS_PER_DAY, 3650.0)
    pi_target = target_log_uniform_density(t, "sec")

    # Two misspecified models with complementary tail blind spots
    lp_a = _log_normal_log_pdf(t, 0.8, 0.7)
    lp_b = _log_normal_log_pdf(t, 2.2, 0.7)
    alpha = np.array([0.5, 0.5])

    lp_ens, _, _ = combine_propensity_arrays([lp_a, lp_b], alpha)
    w_a = pi_target / np.exp(lp_a)
    w_b = pi_target / np.exp(lp_b)
    w_ens = pi_target / np.exp(lp_ens)

    # Theorem 4(1): worst-case bound w_ens <= min_m(w_m / alpha_m)
    assert np.all(w_ens <= np.minimum(w_a / alpha[0], w_b / alpha[1]) + 1e-9)
    # Theorem 4(2): pointwise HM <= AM dominance over weight arithmetic averaging
    w_arith = alpha[0] * w_a + alpha[1] * w_b
    assert np.all(w_ens <= w_arith + 1e-9)
    # Theorem 4(3): strict second-moment reduction
    assert float(np.mean(w_ens**2)) < float(alpha[0] * np.mean(w_a**2) + alpha[1] * np.mean(w_b**2))


def test_ensemble_ips_eqs_strict_properness() -> None:
    rng = np.random.default_rng(99)
    n = 50_000
    dr = 90
    tau = 0.10
    stability = np.exp(rng.normal(2.0, 0.8, size=n))
    true_ivl = stability * (1.0 / (1.0 - tau) - 1.0) * 9.0

    mu_log = np.log(np.clip(0.6 * true_ivl, 1.0, 1000.0))
    sigma_log = 0.75
    dt = np.clip(np.exp(rng.normal(mu_log, sigma_log)), 1.0 / SECONDS_PER_DAY, 3650.0)
    r_true = 1.0 / (1.0 + dt / (9.0 * stability))
    y = (rng.random(n) < r_true).astype(np.int8)

    # Three noisy, outcome-blind propensity models
    lp_list = [
        _log_normal_log_pdf(dt, mu_log + rng.normal(0.0, 0.25, size=n), sigma_log * 1.15),
        _log_normal_log_pdf(dt, mu_log + rng.normal(0.0, 0.30, size=n), sigma_log * 0.90),
        _log_normal_log_pdf(dt, mu_log + rng.normal(0.0, 0.20, size=n), sigma_log * 1.05),
    ]
    alpha, _ = fit_stacking_weights(np.stack(lp_list, axis=0))
    lp_ens, _, _ = combine_propensity_arrays(lp_list, alpha)
    w_ens = np.minimum(target_log_uniform_density(dt, "sec") / np.maximum(np.exp(lp_ens), 1e-12), 20.0)

    scores: dict[str, float] = {}
    for name, ivl in {
        "oracle": true_ivl,
        "under_0.75x": 0.75 * true_ivl,
        "over_1.35x": 1.35 * true_ivl,
        "always_inf": np.full(n, np.inf),
        "always_zero": np.zeros(n),
    }.items():
        raw, oracle, _ = compute_ips_scheduling_score(dt, y, ivl, w_ens, dr=dr)
        scores[name] = raw / oracle

    assert max(scores, key=lambda k: scores[k]) == "oracle"


def _write_mock_parquet(path: Path, ridx: np.ndarray, lp: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "review_idx": ridx.astype(np.int32),
            "log_pi": lp.astype(np.float64),
            "cdf_lo": lo.astype(np.float64),
            "cdf_hi": hi.astype(np.float64),
        }
    )
    pq.write_table(table, path)


def test_run_ensemble_end_to_end_and_split_isolation(tmp_path: Path) -> None:
    prop_dir = tmp_path / "propensity"
    rng = np.random.default_rng(11)
    members = ["m1", "m2", "m3"]

    # Create disjoint val (5001, 5002) and eval (101, 102) caches
    for split, uids in [("val", [5001, 5002]), ("eval", [101, 102])]:
        for uid in uids:
            ridx = np.arange(1, 51, dtype=np.int32)
            base_lo = np.linspace(0.0, 0.9, len(ridx))
            for idx_m, m in enumerate(members):
                lp = -1.5 - 0.4 * idx_m + rng.normal(0.0, 0.15, size=len(ridx))
                lp = np.minimum(lp, -1e-4)
                lo = np.clip(base_lo + 0.01 * idx_m, 0.0, 0.95)
                hi = np.clip(lo + 0.04, lo, 1.0)
                _write_mock_parquet(prop_dir / "day" / split / m / f"user_{uid}.parquet", ridx, lp, lo, hi)

    rc = propensity_cli_main(
        [
            "ensemble",
            "--members",
            *members,
            "--mode",
            "day",
            "--run-name",
            "ens_test",
            "--propensity-dir",
            str(prop_dir),
            "--val-split",
            "val",
            "--splits",
            "eval",
        ]
    )
    assert rc == 0

    meta = json.loads((prop_dir / "runs" / "ens_test" / "ensemble_day.json").read_text(encoding="utf-8"))
    assert meta["members"] == members
    assert np.isclose(sum(meta["weights"].values()), 1.0, atol=1e-9)
    assert meta["val_nll"] <= min(meta["member_val_nll"].values()) + 1e-9
    assert (prop_dir / "day" / "eval" / "ens_test" / "user_101.parquet").exists()

    # Overlap between val and eval must raise ValueError (Gate 1 isolation)
    ridx = np.arange(1, 11, dtype=np.int32)
    for m in members:
        _write_mock_parquet(
            prop_dir / "day" / "eval" / m / "user_5001.parquet",
            ridx,
            np.full(len(ridx), -2.0),
            np.full(len(ridx), 0.1),
            np.full(len(ridx), 0.2),
        )
    with pytest.raises(ValueError, match="overlaps"):
        run_ensemble(
            members=members,
            mode="day",
            run_name="ens_bad",
            propensity_dir=prop_dir,
            val_split="val",
            splits=("eval",),
        )
