import numpy as np

from metric import default_metrics
from metric.auc import compute_auc
from metric.logloss import compute_logloss
from metric.scheduling import compute_scheduling_score, compute_scheduling_skill
from metric.stats import bootstrap_mean_ci


def test_future_lapse_busts_infinite_interval():
    delta_t = np.array([10.0, 10.0])
    y = np.array([1, 1], dtype=np.int8)
    delta_lapse = np.array([50.0, np.inf])

    # Honest scheduler predicts 20 days -> safe on both
    raw_h, oracle_h = compute_scheduling_score(delta_t, y, delta_lapse, np.array([20.0, 20.0]), dr=90)
    assert np.isclose(raw_h, 0.10)
    assert np.isclose(raw_h / oracle_h, 1.0)

    # Cheating scheduler predicts +inf -> busted on card 0 (-0.9), wins on card 1 (+0.1) -> avg -0.4
    raw_c, _ = compute_scheduling_score(delta_t, y, delta_lapse, np.array([1e9, 1e9]), dr=90)
    assert np.isclose(raw_c, -0.40)
    assert compute_scheduling_skill(delta_t, y, delta_lapse, np.array([1e9, 1e9]), dr=90) < 0.0

    # Literal +inf matches the finite-limit behavior (never-lapsed card with delta_lapse=+inf is not busted)
    raw_inf, _ = compute_scheduling_score(delta_t, y, delta_lapse, np.array([np.inf, np.inf]), dr=90)
    assert np.isclose(raw_inf, -0.40)


def test_elementary_score_strictly_proper_on_synthetic_lifespans():
    rng = np.random.default_rng(0)
    n = 50_000
    t_star = rng.exponential(scale=100.0, size=n)
    delta_t = rng.uniform(1.0, 40.0, size=n)
    y = (delta_t < t_star).astype(np.int8)
    delta_lapse = np.where(y == 0, delta_t, np.inf)

    true_q = -100.0 * np.log(0.9)
    scores = {
        cand: compute_scheduling_skill(delta_t, y, delta_lapse, np.full(n, cand), dr=90)
        for cand in [3.0, 6.0, true_q, 20.0, 35.0]
    }
    assert scores[true_q] == max(scores.values())


def test_logloss_auc_and_bootstrap_ci():
    y = np.array([1, 1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.7, 0.3])
    assert compute_logloss(y, p) < 0.35
    assert compute_auc(y, p) == 1.0

    ci_strict = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, float("nan")], n_resamples=200, seed=0)
    assert ci_strict.n == 4
    assert np.isnan(ci_strict.mean)
    ci = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0], n_resamples=200, seed=0)
    assert ci.n == 4
    assert np.isclose(ci.mean, 2.5)
    assert ci.ci_low <= ci.mean <= ci.ci_high


def test_default_metrics_protocol_end_to_end():
    metrics = default_metrics([80, 90], n_resamples=100, seed=0)
    y = np.array([1, 1, 0, 1, 1], dtype=np.int8)
    dt = np.array([5.0, 10.0, 20.0, 8.0, 12.0])
    dl = np.array([np.inf, 40.0, 20.0, np.inf, np.inf])
    p = np.array([0.9, 0.85, 0.2, 0.88, 0.82])
    intervals = {80: np.full(5, 15.0), 90: np.full(5, 10.0)}

    for m in metrics:
        u1 = m.score_user(y=y, delta_t=dt, delta_lapse=dl, p_recall=p, intervals=intervals)
        u2 = m.score_user(y=y, delta_t=dt, delta_lapse=dl, p_recall=p, intervals=intervals)
        agg = m.aggregate([u1, u2])
        assert isinstance(agg, dict)
        if m.name == "scheduling":
            assert "90" in agg
            assert "ci_low" in agg["90"]
        else:
            assert agg["n"] == 2 and "mean" in agg
