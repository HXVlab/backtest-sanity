"""Synthetic demo data (clearly synthetic: used for tests and the quick demo only)."""
import numpy as np


def synthetic_market(T=1500, N=80, seed=1, delist_share=0.2, drift=0.0003, vol=0.02):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, size=(T, N))
    P = 100 * np.cumprod(1 + rets, axis=0)
    for j in rng.choice(N, size=int(N * delist_share), replace=False):
        P[rng.integers(T // 3, T - 20):, j] = np.nan
    return P


def momentum(k=8, lookback=120):
    def select(hist, t):
        if hist.shape[0] <= lookback:
            return np.array([], dtype=int)
        last, past = hist[-1], hist[-lookback]
        ok = ~np.isnan(last) & ~np.isnan(past)
        mom = np.where(ok, last / past - 1, -np.inf)
        return np.argsort(mom)[::-1][:k]
    return select
