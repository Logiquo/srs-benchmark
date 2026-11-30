from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from algorithm.base import BaseScheduler, PredictionOutput
from benchmark.config import Mode
from benchmark.data import UserData


def assert_no_future_leakage(
    scheduler: BaseScheduler,
    user: UserData,
    target_drs: Sequence[int] = (80, 90),
    mode: Mode = "day",
) -> None:
    """Reusable causality test for any vectorized or streaming scheduler.

    Verifies:
    1. True prefix-truncation invariance: truncating ``revlogs`` to ``[:k]`` leaves predictions for ``< k`` identical.
    2. Future-row full perturbation: mutating all columns of rows ``>= k`` leaves predictions for ``< k`` identical.
    3. Current-outcome masking: mutating ``rating[idx]`` and ``duration[idx]`` leaves both ``p_recall[idx]``
       and ``intervals[dr][idx]`` unchanged.
    4. Current-interval elapsed-time isolation: mutating ``elapsed_days[idx]``, ``elapsed_seconds[idx]``,
       and ``day_offset[idx:]`` leaves ``intervals[dr][idx]`` unchanged (while ``p_recall[idx]`` may change,
       since ``p_recall`` is evaluated at review time after waiting ``Delta_idx``, whereas ``I_idx`` must be
       scheduled before ``Delta_idx`` is observed).
    """
    dr_list = list(target_drs)
    n = len(user.revlogs)
    assert n >= 20, "Need at least 20 reviews for causality test"
    k = n // 2

    pred_orig = scheduler.predict_user(user, dr_list, mode)
    m_orig = pred_orig.review_idx < k

    # 1. True prefix-truncation invariance: drop all rows >= k
    rev_trunc = user.revlogs.iloc[:k].copy()
    pred_trunc = scheduler.predict_user(
        UserData(user_id=user.user_id, revlogs=rev_trunc),
        dr_list,
        mode,
    )
    m_trunc = pred_trunc.review_idx < k
    np.testing.assert_array_equal(pred_orig.review_idx[m_orig], pred_trunc.review_idx[m_trunc])
    np.testing.assert_allclose(
        pred_orig.p_recall[m_orig], pred_trunc.p_recall[m_trunc], rtol=0, atol=1e-6, equal_nan=True
    )
    for dr in dr_list:
        np.testing.assert_allclose(
            pred_orig.intervals[dr][m_orig],
            pred_trunc.intervals[dr][m_trunc],
            rtol=1e-5,
            atol=1e-6,
            equal_nan=True,
        )

    # 2. Perturb ALL columns of future rows >= k (labels, durations, timestamps, states, card_ids)
    rev_fut = user.revlogs.copy()
    rng = np.random.default_rng(12345)
    n_fut = n - k
    rev_fut.loc[k:, "rating"] = rng.integers(1, 5, size=n_fut).astype(rev_fut["rating"].dtype)
    rev_fut.loc[k:, "duration"] = rng.integers(500, 30000, size=n_fut).astype(rev_fut["duration"].dtype)
    fut_dt = rng.integers(1, 30, size=n_fut)
    rev_fut.loc[k:, "elapsed_days"] = fut_dt.astype(rev_fut["elapsed_days"].dtype)
    rev_fut.loc[k:, "elapsed_seconds"] = (fut_dt * 86400).astype(rev_fut["elapsed_seconds"].dtype)
    base_day = int(rev_fut.loc[k - 1, "day_offset"])
    rev_fut.loc[k:, "day_offset"] = (base_day + np.cumsum(fut_dt)).astype(rev_fut["day_offset"].dtype)
    rev_fut.loc[k:, "state"] = rng.integers(1, 4, size=n_fut).astype(rev_fut["state"].dtype)
    max_cid = int(rev_fut["card_id"].max()) + 1
    rev_fut.loc[k:, "card_id"] = rng.integers(max_cid, max_cid + 20, size=n_fut).astype(rev_fut["card_id"].dtype)
    pred_fut = scheduler.predict_user(
        UserData(user_id=user.user_id, revlogs=rev_fut),
        dr_list,
        mode,
    )

    m_fut = pred_fut.review_idx < k
    np.testing.assert_array_equal(pred_orig.review_idx[m_orig], pred_fut.review_idx[m_fut])
    np.testing.assert_allclose(
        pred_orig.p_recall[m_orig], pred_fut.p_recall[m_fut], rtol=0, atol=1e-6, equal_nan=True
    )
    for dr in dr_list:
        np.testing.assert_allclose(
            pred_orig.intervals[dr][m_orig],
            pred_fut.intervals[dr][m_fut],
            rtol=1e-5,
            atol=1e-6,
            equal_nan=True,
        )

    # Pick an evaluated row >= k for single-row masking checks (never silently skipped)
    cand_positions = np.where(pred_orig.review_idx >= k)[0]
    assert len(cand_positions) > 0, "Expected at least one evaluated review at index >= k"
    pos_cur_orig = int(cand_positions[0])
    idx_cur = int(pred_orig.review_idx[pos_cur_orig])

    # 3. Mutate ONLY row idx_cur's own rating & duration -> both p_recall and intervals at idx_cur must not change
    rev_cur = user.revlogs.copy()
    rev_cur.loc[idx_cur, "rating"] = 1 if int(rev_cur.loc[idx_cur, "rating"]) > 1 else 4
    rev_cur.loc[idx_cur, "duration"] = int(rev_cur.loc[idx_cur, "duration"]) + 9999
    pred_cur = scheduler.predict_user(
        UserData(user_id=user.user_id, revlogs=rev_cur),
        dr_list,
        mode,
    )

    pos_cur_new = np.where(pred_cur.review_idx == idx_cur)[0]
    assert len(pos_cur_new) == 1
    assert np.isclose(
        pred_orig.p_recall[pos_cur_orig], pred_cur.p_recall[pos_cur_new[0]], rtol=0, atol=1e-6, equal_nan=True
    )
    for dr in dr_list:
        assert np.isclose(
            pred_orig.intervals[dr][pos_cur_orig],
            pred_cur.intervals[dr][pos_cur_new[0]],
            rtol=0,
            atol=1e-6,
            equal_nan=True,
        )

    # 4. Mutate row idx_ivl's elapsed time (and shift day_offset[idx_ivl:] to keep monotonicity) ->
    #    intervals[dr][idx_ivl] MUST NOT change (p_recall[idx_ivl] is allowed to change).
    #    Prefer a row where at least one DR emits a positive interval so conditional peeking is caught.
    pos_ivl_orig = pos_cur_orig
    for pos in cand_positions:
        if any(bool(pred_orig.intervals[dr][pos] > 0.0) for dr in dr_list):
            pos_ivl_orig = int(pos)
            break
    idx_ivl = int(pred_orig.review_idx[pos_ivl_orig])

    rev_dt = user.revlogs.copy()
    extra_days = 17
    rev_dt.loc[idx_ivl, "elapsed_days"] = int(rev_dt.loc[idx_ivl, "elapsed_days"]) + extra_days
    rev_dt.loc[idx_ivl, "elapsed_seconds"] = int(rev_dt.loc[idx_ivl, "elapsed_seconds"]) + extra_days * 86400
    rev_dt.loc[idx_ivl:, "day_offset"] = rev_dt.loc[idx_ivl:, "day_offset"] + extra_days
    pred_dt = scheduler.predict_user(
        UserData(user_id=user.user_id, revlogs=rev_dt),
        dr_list,
        mode,
    )

    pos_ivl_new = np.where(pred_dt.review_idx == idx_ivl)[0]
    assert len(pos_ivl_new) == 1
    for dr in dr_list:
        assert np.isclose(
            pred_orig.intervals[dr][pos_ivl_orig],
            pred_dt.intervals[dr][pos_ivl_new[0]],
            rtol=0,
            atol=1e-6,
            equal_nan=True,
        )


def _make_synthetic_user(n: int = 60) -> UserData:
    rng = np.random.default_rng(7)
    card_ids = np.tile(np.arange(10), n // 10)
    day_offsets = np.cumsum(rng.integers(1, 5, size=n))
    elapsed_days = rng.integers(1, 10, size=n).astype(np.int64)
    elapsed_seconds = elapsed_days * 86400
    ratings = rng.choice([1, 2, 3, 4], size=n, p=[0.1, 0.1, 0.6, 0.2])
    df = pd.DataFrame({
        "card_id": card_ids,
        "day_offset": day_offsets,
        "elapsed_days": elapsed_days,
        "elapsed_seconds": elapsed_seconds,
        "rating": ratings,
        "state": np.ones(n, dtype=np.int64),
        "duration": rng.integers(1000, 10000, size=n),
    })
    return UserData(user_id=999, revlogs=df)


class _CausalDummyScheduler:
    name = "causal-dummy"
    supported_modes = ("day", "sec")
    needs_metadata = False

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        n = len(user.revlogs)
        idx = np.arange(n, dtype=np.int32)
        dt = user.revlogs["elapsed_days"].to_numpy(dtype=np.float64)
        # p_recall legitimately depends on current row's elapsed_days, while intervals do not
        p = np.exp(-0.02 * dt)
        intervals = {dr: np.full(n, 10.0 * (100 - dr) / 10.0, dtype=np.float64) for dr in target_drs}
        return PredictionOutput(review_idx=idx, p_recall=p, intervals=intervals)


class _LeakyDummyScheduler:
    name = "leaky-dummy"
    supported_modes = ("day", "sec")
    needs_metadata = False

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        # Deliberate leakage: peeks at global mean rating across all future reviews!
        n = len(user.revlogs)
        mean_pass = float((user.revlogs["rating"] > 1).mean())
        idx = np.arange(n, dtype=np.int32)
        p = np.full(n, mean_pass, dtype=np.float64)
        intervals = {dr: np.full(n, 10.0 * mean_pass, dtype=np.float64) for dr in target_drs}
        return PredictionOutput(review_idx=idx, p_recall=p, intervals=intervals)


class _LengthLeakyDummyScheduler:
    name = "length-leaky-dummy"
    supported_modes = ("day", "sec")
    needs_metadata = False

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        # Deliberate leakage: peeks at total review sequence length
        n = len(user.revlogs)
        idx = np.arange(n, dtype=np.int32)
        p = np.full(n, 0.9, dtype=np.float64)
        intervals = {dr: np.full(n, float(n), dtype=np.float64) for dr in target_drs}
        return PredictionOutput(review_idx=idx, p_recall=p, intervals=intervals)


class _FutureDeltaLeakyDummyScheduler:
    name = "future-delta-leaky-dummy"
    supported_modes = ("day", "sec")
    needs_metadata = False

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        # Deliberate leakage: peeks at future elapsed_days
        n = len(user.revlogs)
        dt = user.revlogs["elapsed_days"].to_numpy(dtype=np.float64)
        next_dt = np.roll(dt, -1)
        next_dt[-1] = 1.0
        idx = np.arange(n, dtype=np.int32)
        p = np.full(n, 0.9, dtype=np.float64)
        intervals = {dr: next_dt.copy() for dr in target_drs}
        return PredictionOutput(review_idx=idx, p_recall=p, intervals=intervals)


class _IntervalDeltaLeakyDummyScheduler:
    name = "interval-delta-leaky-dummy"
    supported_modes = ("day", "sec")
    needs_metadata = False

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        # Deliberate leakage: peeks at current row's delta_t to emit I_i = delta_t[i] if p_hat >= DR else 0.0
        n = len(user.revlogs)
        col = "elapsed_seconds" if mode == "sec" else "elapsed_days"
        dt = user.revlogs[col].to_numpy(dtype=np.float64)
        if mode == "sec":
            dt = dt / 86400.0
        idx = np.arange(n, dtype=np.int32)
        p = np.full(n, 0.95, dtype=np.float64)
        intervals = {dr: np.where(p >= dr / 100.0, dt, 0.0) for dr in target_drs}
        return PredictionOutput(review_idx=idx, p_recall=p, intervals=intervals)


def test_causality_harness_accepts_causal_and_rejects_leaky():
    user = _make_synthetic_user()
    assert_no_future_leakage(_CausalDummyScheduler(), user)
    for leaky in (
        _LeakyDummyScheduler(),
        _LengthLeakyDummyScheduler(),
        _FutureDeltaLeakyDummyScheduler(),
        _IntervalDeltaLeakyDummyScheduler(),
    ):
        with pytest.raises(AssertionError):
            assert_no_future_leakage(leaky, user)


@pytest.mark.parametrize("algo_name", ["avg", "moving_avg", "echo"])
@pytest.mark.parametrize("mode", ["day", "sec"])
def test_baseline_schedulers_causality(algo_name: str, mode: Mode):
    from algorithm.registry import create_scheduler

    user = _make_synthetic_user(n=80)
    sched = create_scheduler(algo_name)
    assert_no_future_leakage(sched, user, target_drs=[80, 90], mode=mode)
    pred = sched.predict_user(user, [80, 90], mode)
    pred.validate([80, 90])


@pytest.mark.parametrize(
    "algo_name",
    [
        "fsrs_v4_5",
        "fsrs_v6_default",
        "fsrs_v7_default",
        "sm2",
        "hlr",
        "ebisu_v2",
        "dash",
        "act_r",
        "sbd",
        "logistic_regression",
    ],
)
@pytest.mark.parametrize("mode", ["day", "sec"])
def test_real_schedulers_causality(algo_name: str, mode: Mode):
    from algorithm.registry import create_scheduler

    user = _make_synthetic_user(n=80)
    sched = create_scheduler(algo_name)
    assert_no_future_leakage(sched, user, target_drs=[80, 90], mode=mode)
    pred = sched.predict_user(user, [80, 90], mode)
    pred.validate([80, 90])
