import numpy as np
from backtest_sanity import run_backtest, metrics, random_twin, survivorship, sanity_report
from backtest_sanity.demo import synthetic_market, momentum


def test_no_lookahead_future_price_not_visible():
    P = synthetic_market(T=300, N=20, seed=3)
    seen = []

    def sel(hist, t):
        seen.append((hist.shape[0], t))
        return np.array([0, 1])

    run_backtest(P, sel, rebalance=20, start=40)
    assert all(rows == t + 1 for rows, t in seen)


def test_zero_cost_equal_to_equal_weight_when_one_asset():
    P = np.array([[100.0], [110.0], [121.0], [133.1]])
    r = run_backtest(P, lambda h, t: np.array([0]), rebalance=1, cost_bps=0, start=0)
    assert abs(r["equity"][-1] - 1.331) < 1e-9


def test_costs_reduce_return():
    P = synthetic_market(T=500, N=30, seed=5)
    a = metrics(run_backtest(P, momentum(5, 60), 10, 0, 60)["equity"])["cagr"]
    b = metrics(run_backtest(P, momentum(5, 60), 10, 100, 60)["equity"])["cagr"]
    assert b < a


def test_delisted_asset_is_frozen_not_gained():
    P = np.array([[100.0, 100.0], [100.0, 100.0], [100.0, np.nan], [100.0, np.nan], [100.0, np.nan]])
    r = run_backtest(P, lambda h, t: np.array([1]), rebalance=100, cost_bps=0, start=0)
    assert abs(r["equity"][-1] - 1.0) < 1e-9


def test_survivorship_counts_ended_assets():
    P = synthetic_market(T=400, N=50, seed=2, delist_share=0.2)
    s = survivorship(P)
    assert s["ended_early"] == 10 and abs(s["share"] - 0.2) < 1e-9


def test_random_strategy_is_not_flagged_as_better_than_random():
    P = synthetic_market(T=900, N=60, seed=11)
    rng = np.random.default_rng(0)
    sel = lambda h, t: rng.choice(np.flatnonzero(~np.isnan(h[-1])), 8, replace=False)
    rep = sanity_report(P, sel, n_twins=15, rebalance=21)
    assert rep.twin["p_value"] > 0.05


def test_twins_are_deterministic():
    P = synthetic_market(T=500, N=30, seed=4)
    a = random_twin(P, momentum(5, 60), n_twins=5, seed=7)["twin_cagr"]
    b = random_twin(P, momentum(5, 60), n_twins=5, seed=7)["twin_cagr"]
    assert a == b


def test_strategy_with_real_edge_beats_twins():
    rng = np.random.default_rng(0)
    T, N = 800, 40
    base = rng.normal(0.0002, 0.015, size=(T, N))
    base[:, :5] += 0.0015          # five assets with a genuine drift
    P = 100 * np.cumprod(1 + base, axis=0)
    sel = lambda h, t: np.arange(5)  # (oracle) picks the good ones
    rep = sanity_report(P, sel, n_twins=20, rebalance=21)
    assert rep.twin["percentile"] >= 95 and rep.twin["p_value"] < 0.1
