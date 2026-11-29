import numpy as np

from metric import default_metrics
from metric.auc import compute_auc
from metric.ips_scheduling import compute_ips_scheduling_score, compute_ips_weights
from metric.logloss import compute_logloss
from metric.stats import bootstrap_mean_ci


def test_ips_elementary_score_strictly_proper_on_synthetic_lifespans():
    rng = np.random.default_rng(0)
    n = 50_000
    t_star = rng.exponential(scale=100.0, size=n)
    delta_t = rng.uniform(1.0, 40.0, size=n)
    y = (delta_t < t_star).astype(np.int8)
    # Uniform density over [1, 40]: log_pi = -log(39)
    log_pi = np.full(n, -np.log(39.0), dtype=np.float64)
    weights = compute_ips_weights(delta_t, log_pi, mode="sec", clip_max=20.0)

    true_q = -100.0 * np.log(0.9)
    scores = {}
    for cand in [3.0, 6.0, true_q, 20.0, 35.0]:
        raw, oracle, _ = compute_ips_scheduling_score(delta_t, y, np.full(n, cand), weights, dr=90)
        scores[cand] = raw / oracle
    assert scores[true_q] == max(scores.values())


def test_ips_scheduling_allows_nan_intervals():
    dt = np.array([5.0, 10.0, 20.0])
    y = np.array([1, 1, 0], dtype=np.int8)
    weights = np.ones(3, dtype=np.float64)
    raw, oracle, ess = compute_ips_scheduling_score(dt, y, np.full(3, np.nan), weights, dr=90)
    assert np.isnan(raw) and np.isnan(oracle) and np.isnan(ess)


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
    metrics = default_metrics([80, 90], mode="day", n_resamples=100, seed=0)
    y = np.array([1, 1, 0, 1, 1], dtype=np.int8)
    dt = np.array([5.0, 10.0, 20.0, 8.0, 12.0])
    log_pi = np.full(5, -3.0, dtype=np.float64)
    p = np.array([0.9, 0.85, 0.2, 0.88, 0.82])
    intervals = {80: np.full(5, 15.0), 90: np.full(5, 10.0)}

    for m in metrics:
        u1 = m.score_user(y=y, delta_t=dt, p_recall=p, intervals=intervals, log_pi=log_pi)
        u2 = m.score_user(y=y, delta_t=dt, p_recall=p, intervals=intervals, log_pi=log_pi)
        agg = m.aggregate([u1, u2])
        assert isinstance(agg, dict)
        if m.name == "scheduling":
            assert "90" in agg
            assert "ci_low" in agg["90"]
            assert "ess_median" in agg["90"]
        else:
            assert agg["n"] == 2 and "mean" in agg
