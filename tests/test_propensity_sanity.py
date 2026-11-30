from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark.data import UserData
from metric.ips_scheduling import IPSSchedulingMetric
from propensity.bins import SECONDS_PER_DAY, SecLogBinSpec
from propensity.cli import main as propensity_cli_main
from propensity.config import load_propensity_config
from propensity.registry import create_propensity, list_propensities, load_propensity
from propensity.sanity import (
    check_gate1_split_isolation,
    check_gate2_causality,
    check_gate3_normalization,
    check_gate4_synthetic_oracle,
)


def _make_synthetic_user(user_id: int = 101, n_reviews: int = 120, seed: int = 7) -> UserData:
    rng = np.random.default_rng(seed)
    n_cards = 15
    cids = rng.integers(1, n_cards + 1, size=n_reviews)
    decks = (cids % 3) + 1
    ratings = rng.choice([1, 2, 3, 4], size=n_reviews, p=[0.18, 0.12, 0.55, 0.15])
    durations = rng.integers(1500, 15000, size=n_reviews)

    day_offsets = np.zeros(n_reviews, dtype=np.int64)
    elapsed_days = np.zeros(n_reviews, dtype=np.int64)
    elapsed_seconds = np.zeros(n_reviews, dtype=np.int64)
    states = np.ones(n_reviews, dtype=np.int64)

    last_day: dict[int, int] = {}
    last_sec: dict[int, int] = {}
    cur_sec = 0
    for i in range(n_reviews):
        c = int(cids[i])
        # Mix of same-day learning steps and multi-day reviews
        if rng.random() < 0.35:
            cur_sec += int(rng.integers(30, 1800))
        else:
            cur_sec += int(rng.integers(1, 8)) * int(SECONDS_PER_DAY)
        cur_day = cur_sec // int(SECONDS_PER_DAY)
        day_offsets[i] = cur_day
        if c in last_day:
            elapsed_days[i] = cur_day - last_day[c]
            elapsed_seconds[i] = max(cur_sec - last_sec[c], 1)
            states[i] = 2 if elapsed_days[i] >= 1 else 1
        else:
            elapsed_days[i] = -1
            elapsed_seconds[i] = -1
            states[i] = 0
        last_day[c] = cur_day
        last_sec[c] = cur_sec

    df = pd.DataFrame(
        {
            "card_id": cids,
            "note_id": cids,
            "deck_id": decks,
            "parent_id": np.zeros(n_reviews, dtype=np.int64),
            "preset_id": np.zeros(n_reviews, dtype=np.int64),
            "review_time": np.arange(n_reviews, dtype=np.int64) * 1000,
            "day_offset": day_offsets,
            "elapsed_days": elapsed_days,
            "elapsed_seconds": elapsed_seconds,
            "rating": ratings,
            "state": states,
            "duration": durations,
        }
    )
    return UserData(user_id=user_id, revlogs=df)


def _fit_tiny_policy(name: str, user: UserData):
    if name == "lgbm_hist":
        pytest.importorskip("lightgbm")
        pol = create_propensity(name, n_bins=12, n_jobs=2)
        pol.fit_users([user], num_boost_round=10, min_child_samples=5, seed=42)
        return pol
    if name == "mdn":
        pol = create_propensity(name, n_components=4, hidden_dim=32, n_blocks=1, device="cpu")
        pol.fit_users([user], epochs=3, batch_size=64, seed=42)
        return pol
    pol = create_propensity(name, n_bins=32, hidden_dim=32, n_blocks=1, device="cpu")
    pol.fit_users([user], epochs=3, batch_size=64, seed=42)
    return pol


def test_sec_log_bin_spec_normalization() -> None:
    spec = SecLogBinSpec(n_bins=64)
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 64))
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    log_probs = np.log(probs)

    # Check continuous PDF integrates to 1 in u = log(t)
    u_grid = np.linspace(spec.log_min, spec.log_max, 4096)
    t_grid = np.exp(u_grid)
    log_pdf = spec.log_pdf_grid_from_log_probs(log_probs, t_grid)
    integrals = np.trapezoid(np.exp(log_pdf) * t_grid[None, :], u_grid, axis=1)
    np.testing.assert_allclose(integrals, 1.0, atol=2e-3)

    # Check day PMF projection sums to 1 over d = 1..3650
    day_grid = np.arange(1, 3651, dtype=np.float64)
    day_log_pmf = spec.day_log_pmf_grid_from_probs(probs, day_grid)
    sums = np.sum(np.exp(day_log_pmf), axis=1)
    np.testing.assert_allclose(sums, 1.0, atol=1e-5)


@pytest.mark.parametrize("name", ["resmlp_hist", "mdn", "lgbm_hist"])
def test_registered_propensity_gates_and_roundtrip(name: str, tmp_path: Path) -> None:
    assert name in list_propensities()
    train_user = _make_synthetic_user(user_id=5001, n_reviews=200, seed=11)
    eval_user = _make_synthetic_user(user_id=101, n_reviews=120, seed=29)
    policy = _fit_tiny_policy(name, train_user)

    # Gate 1: disjoint passes, overlap fails
    g1_ok = check_gate1_split_isolation(policy, [101, 102, 103])
    assert g1_ok.passed, g1_ok.details
    g1_bad = check_gate1_split_isolation(policy, [101, 5001])
    assert not g1_bad.passed

    # Gate 2 & Gate 3 in BOTH day and sec modes
    for mode in ("day", "sec"):
        g2 = check_gate2_causality(policy, eval_user, mode=mode)
        assert g2.passed, f"{name} ({mode}) failed Gate 2: {g2.details}"

        g3 = check_gate3_normalization(policy, eval_user, mode=mode)
        assert g3.passed, f"{name} ({mode}) failed Gate 3: {g3.details}"

    # Save / load round-trip
    ext = "json" if name == "lgbm_hist" else "pt"
    ckpt = tmp_path / f"{name}.{ext}"
    policy.save(ckpt)
    load_kwargs = {"n_jobs": 2} if name == "lgbm_hist" else {"device": "cpu"}
    reloaded = load_propensity(name, ckpt, **load_kwargs)
    assert reloaded.train_user_ids == policy.train_user_ids
    for mode in ("day", "sec"):
        p1 = policy.predict_log_density(eval_user, mode)
        p2 = reloaded.predict_log_density(eval_user, mode)
        np.testing.assert_array_equal(p1.review_idx, p2.review_idx)
        np.testing.assert_allclose(p1.log_pi, p2.log_pi, rtol=0, atol=1e-6)


@pytest.mark.parametrize("cfg_rel", ["resmlp/default.toml", "mdn/default.toml", "lgbm/default.toml"])
def test_committed_propensity_toml_configs(cfg_rel: str) -> None:
    cfg = load_propensity_config(Path("configs/propensity") / cfg_rel)
    assert cfg.model_name in list_propensities()
    assert len(cfg.train_user_ids) > 0
    assert len(cfg.val_user_ids) > 0
    assert len(cfg.eval_user_ids) > 0
    assert set(cfg.train_user_ids).isdisjoint(cfg.val_user_ids)
    assert set(cfg.train_user_ids).isdisjoint(cfg.eval_user_ids)
    assert set(cfg.val_user_ids).isdisjoint(cfg.eval_user_ids)


def test_propensity_cli_list(capsys: pytest.CaptureFixture[str]) -> None:
    rc = propensity_cli_main(["--list"])
    assert rc == 0
    out = capsys.readouterr().out.splitlines()
    assert set(out) == {"lgbm_hist", "mdn", "resmlp_hist"}


def test_gate4_synthetic_oracle_properness() -> None:
    g4 = check_gate4_synthetic_oracle(n_samples=40_000, dr=90, clip_max=20.0, seed=42)
    assert g4.passed, g4.details


def test_ips_scheduling_metric_interface() -> None:
    rng = np.random.default_rng(0)
    n = 200
    dt = rng.integers(1, 30, size=n).astype(np.float64)
    y = (rng.random(n) < 0.85).astype(np.int8)
    log_pi = np.full(n, -3.0, dtype=np.float64)
    intervals = {80: np.full(n, 15.0), 90: np.full(n, 8.0)}

    metric = IPSSchedulingMetric((80, 90), mode="day", clip_max=20.0, n_resamples=50, seed=42)
    assert metric.name == "scheduling"
    u1 = metric.score_user(y=y, delta_t=dt, intervals=intervals, log_pi=log_pi)
    u2 = metric.score_user(y=y, delta_t=dt, intervals=intervals, log_pi=log_pi)
    agg = metric.aggregate([u1, u2])
    assert "80" in agg and "90" in agg
    assert np.isfinite(agg["90"]["skill"])
    assert 0.0 < agg["90"]["ess_median"] <= 1.0


def test_gate5_fails_closed_when_cdf_missing():
    from propensity.sanity import check_gate5_calibration_and_ess

    dt = np.array([1.0, 2.0, 5.0, 10.0, 20.0])
    lp = np.log(np.array([0.3, 0.25, 0.2, 0.15, 0.1]))
    res = check_gate5_calibration_and_ess([lp], [dt], [None], [None], mode="day")
    assert not res.passed
    assert not res.details["pit_ok"]
