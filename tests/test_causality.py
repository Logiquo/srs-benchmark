from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from benchmark.config import Mode
from benchmark.data import UserData
from algorithm.base import BaseScheduler, PredictionOutput


def assert_no_future_leakage(
    scheduler: BaseScheduler,
    user: UserData,
    target_drs: list[int] = [80, 90],
    mode: Mode = "day",
) -> None:
    """Reusable causality test for any vectorized or streaming scheduler.

    Verifies:
    1. Prefix-truncation invariance: mutating all reviews at index >= K leaves predictions for < K bit-identical.
    2. Current-label masking: mutating rating[k] and duration[k] leaves predictions at index k unchanged.
    """
    n = len(user.revlogs)
    assert n >= 20, "Need at least 20 reviews for causality test"
    k = n // 2

    pred_orig = scheduler.predict_user(user, target_drs, mode)

    # 1. Perturb all future rows >= k
    rev_fut = user.revlogs.copy()
    rng = np.random.default_rng(12345)
    rev_fut.loc[k:, "rating"] = rng.integers(1, 5, size=n - k).astype(rev_fut["rating"].dtype).astype(rev_fut["rating"].dtype)
    rev_fut.loc[k:, "duration"] = rng.integers(500, 30000, size=n - k).astype(rev_fut["duration"].dtype).astype(rev_fut["duration"].dtype)
    pred_fut = scheduler.predict_user(
        UserData(user_id=user.user_id, revlogs=rev_fut),
        target_drs,
        mode,
    )

    m_orig = pred_orig.review_idx < k
    m_fut = pred_fut.review_idx < k
    np.testing.assert_array_equal(pred_orig.review_idx[m_orig], pred_fut.review_idx[m_fut])
    np.testing.assert_allclose(
        pred_orig.p_recall[m_orig], pred_fut.p_recall[m_fut], rtol=0, atol=1e-6, equal_nan=True
    )
    for dr in target_drs:
        np.testing.assert_allclose(
            pred_orig.intervals[dr][m_orig],
            pred_fut.intervals[dr][m_fut],
            rtol=0,
            atol=1e-6,
            equal_nan=True,
        )

    # 2. Mutate ONLY row k's own rating & duration -> prediction at row k itself must not change
    rev_cur = user.revlogs.copy()
    rev_cur.loc[k, "rating"] = 1 if int(rev_cur.loc[k, "rating"]) > 1 else 4
    rev_cur.loc[k, "duration"] = int(rev_cur.loc[k, "duration"]) + 9999
    pred_cur = scheduler.predict_user(
        UserData(user_id=user.user_id, revlogs=rev_cur),
        target_drs,
        mode,
    )

    pos_orig = np.where(pred_orig.review_idx == k)[0]
    pos_cur = np.where(pred_cur.review_idx == k)[0]
    if len(pos_orig) == 1 and len(pos_cur) == 1:
        assert np.isclose(
            pred_orig.p_recall[pos_orig[0]], pred_cur.p_recall[pos_cur[0]], atol=1e-6, equal_nan=True
        )
        for dr in target_drs:
            assert np.isclose(
                pred_orig.intervals[dr][pos_orig[0]],
                pred_cur.intervals[dr][pos_cur[0]],
                atol=1e-6,
                equal_nan=True,
            )


def _make_synthetic_user(n: int = 60) -> UserData:
    rng = np.random.default_rng(7)
    card_ids = np.repeat(np.arange(10), n // 10)
    day_offsets = np.cumsum(rng.integers(1, 5, size=n))
    elapsed_days = np.ones(n, dtype=np.int64) * 5
    elapsed_seconds = elapsed_days * 86400
    ratings = rng.choice([1, 2, 3, 4], size=n, p=[0.15, 0.15, 0.55, 0.15])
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
        p = np.full(n, 0.9, dtype=np.float64)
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


def test_causality_harness_accepts_causal_and_rejects_leaky():
    user = _make_synthetic_user()
    assert_no_future_leakage(_CausalDummyScheduler(), user)
    with pytest.raises(AssertionError):
        assert_no_future_leakage(_LeakyDummyScheduler(), user)


@pytest.mark.parametrize("algo_name", ["avg", "moving_avg", "echo"])
@pytest.mark.parametrize("mode", ["day", "sec"])
def test_baseline_schedulers_causality(algo_name: str, mode: Mode):
    from algorithm.registry import create_scheduler

    user = _make_synthetic_user(n=80)
    sched = create_scheduler(algo_name)
    assert_no_future_leakage(sched, user, target_drs=[80, 90], mode=mode)
    pred = sched.predict_user(user, [80, 90], mode)
    pred.validate([80, 90])
