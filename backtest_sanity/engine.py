"""Minimal, dependency-light backtest engine used by the sanity checks.

Prices are a 2-D array (T periods x N assets). NaN means "not listed / no price".
The engine is deliberately simple and honest:
  * the strategy sees prices[: t + 1] only and decides at the close of period t,
  * positions are held from t to t + 1 (no look-ahead in the engine itself),
  * costs are charged per side on traded notional,
  * an asset whose price turns NaN while held is frozen at its last price
    (a delisting is not silently turned into a gain).
"""
from __future__ import annotations
import numpy as np


def universe(hist: np.ndarray, min_history: int = 30) -> np.ndarray:
    """Default eligible universe: indices with a valid last price and enough history."""
    last = hist[-1]
    ok = ~np.isnan(last)
    if hist.shape[0] >= min_history:
        ok &= (~np.isnan(hist[-min_history:])).all(axis=0)
    return np.flatnonzero(ok)


def run_backtest(prices, select, rebalance: int = 21, cost_bps: float = 40.0,
                 start: int = 60, benchmark_cash: float = 1.0):
    """Run `select(hist, t) -> array of asset indices` (equal weight) every `rebalance` periods.

    Returns dict with 'equity' (T,), 'returns' (T,), 'turnover' and 'n_trades'.
    """
    P = np.asarray(prices, dtype=float)
    T, N = P.shape
    cost = cost_bps / 1e4
    value = np.zeros(N)           # money in each asset
    cash = benchmark_cash
    equity = np.full(T, benchmark_cash, dtype=float)
    turnover = 0.0
    n_trades = 0
    last_valid = np.full(N, np.nan)
    for t in range(T):
        row = P[t]
        if t > 0:
            prev = P[t - 1]
            ok = ~np.isnan(row) & ~np.isnan(prev) & (prev > 0)
            r = np.zeros(N)
            r[ok] = row[ok] / prev[ok] - 1.0
            value *= (1.0 + r)
        total = cash + value.sum()
        if t >= start and (t - start) % rebalance == 0:
            sel = np.asarray(select(P[: t + 1], t), dtype=int)
            sel = sel[~np.isnan(row[sel])] if len(sel) else sel
            target = np.zeros(N)
            if len(sel):
                target[sel] = total / len(sel)
            traded = np.abs(target - value).sum()
            fee = traded * cost
            total_after = total - fee
            if len(sel):
                target = target * (total_after / total) if total > 0 else target
            value = target
            cash = total_after - value.sum() if len(sel) else total_after
            turnover += traded / max(total, 1e-12)
            n_trades += int((np.abs(target - 0) > 0).sum())
        equity[t] = cash + value.sum()
    rets = np.zeros(T)
    rets[1:] = equity[1:] / equity[:-1] - 1.0
    return {"equity": equity, "returns": rets, "turnover": turnover, "n_trades": n_trades}


def metrics(equity: np.ndarray, periods_per_year: int = 252) -> dict:
    eq = np.asarray(equity, dtype=float)
    n = len(eq) - 1
    if n < 2 or eq[0] <= 0 or eq[-1] <= 0:
        return {"cagr": float("nan"), "vol": float("nan"), "sharpe": float("nan"), "max_dd": float("nan")}
    years = n / periods_per_year
    cagr = (eq[-1] / eq[0]) ** (1 / years) - 1
    r = eq[1:] / eq[:-1] - 1
    vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = (r.mean() * periods_per_year) / vol if vol > 0 else float("nan")
    peak = np.maximum.accumulate(eq)
    max_dd = float((eq / peak - 1).min())
    return {"cagr": float(cagr), "vol": float(vol), "sharpe": float(sharpe), "max_dd": max_dd}
