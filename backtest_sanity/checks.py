"""The sanity checks: random twin, cost sensitivity, in/out-of-sample, survivorship."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .engine import run_backtest, metrics, universe


def random_twin(prices, select, n_twins: int = 25, rebalance: int = 21, cost_bps: float = 40.0,
                start: int = 60, seed: int = 0, universe_fn=universe, periods_per_year: int = 252):
    """Run the strategy and `n_twins` random portfolios that pick the SAME NUMBER of assets
    from the SAME eligible universe at the SAME rebalance dates, with the SAME costs."""
    P = np.asarray(prices, dtype=float)
    strat = run_backtest(P, select, rebalance, cost_bps, start)
    s_m = metrics(strat["equity"], periods_per_year)
    twins = []
    for k in range(n_twins):
        rng = np.random.default_rng(seed * 100003 + k)

        def pick(hist, t, _rng=rng):
            chosen = np.asarray(select(hist, t), dtype=int)
            uni = universe_fn(hist)
            m = min(len(chosen), len(uni))
            return _rng.choice(uni, size=m, replace=False) if m else np.array([], dtype=int)

        twins.append(metrics(run_backtest(P, pick, rebalance, cost_bps, start)["equity"], periods_per_year)["cagr"])
    twins = np.array(twins, dtype=float)
    beats = int(np.nansum(twins >= s_m["cagr"]))
    return {
        "strategy_cagr": s_m["cagr"], "twin_cagr": twins.tolist(),
        "twin_p5": float(np.nanpercentile(twins, 5)), "twin_p50": float(np.nanpercentile(twins, 50)),
        "twin_p95": float(np.nanpercentile(twins, 95)),
        "percentile": float(100.0 * np.nanmean(twins < s_m["cagr"])),
        "p_value": (1 + beats) / (len(twins) + 1),
        "strategy": s_m, "result": strat,
    }


def cost_sensitivity(prices, select, costs_bps=(0, 20, 40, 80, 150), rebalance: int = 21,
                     start: int = 60, periods_per_year: int = 252):
    rows = []
    for c in costs_bps:
        r = run_backtest(prices, select, rebalance, c, start)
        rows.append({"cost_bps": c, "cagr": metrics(r["equity"], periods_per_year)["cagr"], "turnover": r["turnover"]})
    return rows


def split_check(equity, frac: float = 0.7, periods_per_year: int = 252):
    eq = np.asarray(equity, dtype=float)
    cut = int(len(eq) * frac)
    a, b = eq[:cut], eq[cut - 1:] / eq[cut - 1] * 1.0
    return {"in_sample": metrics(a, periods_per_year), "out_of_sample": metrics(b, periods_per_year)}


def survivorship(prices, margin: int = 5):
    P = np.asarray(prices, dtype=float)
    T, N = P.shape
    ended = 0
    for j in range(N):
        valid = np.flatnonzero(~np.isnan(P[:, j]))
        if len(valid) and valid[-1] < T - 1 - margin:
            ended += 1
    return {"assets": N, "ended_early": ended, "share": ended / N if N else 0.0}


@dataclass
class Report:
    twin: dict
    costs: list
    split: dict
    surv: dict
    flags: list = field(default_factory=list)
    verdict: str = ""

    def to_text(self) -> str:
        t, s = self.twin, self.split
        pc = lambda x: f"{x * 100:6.1f}%"
        L = ["BACKTEST SANITY REPORT", "=" * 22,
             f"Strategy CAGR: {pc(t['strategy_cagr'])}   Sharpe {t['strategy']['sharpe']:.2f}   max DD {pc(t['strategy']['max_dd'])}",
             f"Random twins ({len(t['twin_cagr'])}): p5 {pc(t['twin_p5'])}  median {pc(t['twin_p50'])}  p95 {pc(t['twin_p95'])}",
             f"Strategy percentile vs twins: {t['percentile']:.0f}   (p-value {t['p_value']:.3f})", "",
             "Cost sensitivity (CAGR):"]
        L += [f"  {r['cost_bps']:>5.0f} bps/side -> {pc(r['cagr'])}  turnover {r['turnover']:.1f}x" for r in self.costs]
        L += ["", f"In-sample CAGR {pc(s['in_sample']['cagr'])}   out-of-sample {pc(s['out_of_sample']['cagr'])}", "",
              f"Survivorship: {self.surv['ended_early']} of {self.surv['assets']} assets end early ({self.surv['share'] * 100:.0f}%)", ""]
        L += [f"FLAG: {f}" for f in self.flags] or ["No flags raised."]
        L += ["", "VERDICT: " + self.verdict]
        return "\n".join(L)

    def to_dict(self) -> dict:
        return {"twin": {k: v for k, v in self.twin.items() if k != "result"}, "costs": self.costs,
                "split": self.split, "survivorship": self.surv, "flags": self.flags, "verdict": self.verdict}


def sanity_report(prices, select, n_twins: int = 25, rebalance: int = 21, cost_bps: float = 40.0,
                  start: int = 60, seed: int = 0, periods_per_year: int = 252) -> Report:
    twin = random_twin(prices, select, n_twins, rebalance, cost_bps, start, seed, periods_per_year=periods_per_year)
    costs = cost_sensitivity(prices, select, (0, cost_bps / 2, cost_bps, cost_bps * 2, cost_bps * 4), rebalance, start, periods_per_year)
    split = split_check(twin["result"]["equity"], 0.7, periods_per_year)
    surv = survivorship(prices)
    flags = []
    if surv["ended_early"] == 0:
        flags.append("no asset ever disappears: survivorship bias likely, results probably inflated")
    ins, oos = split["in_sample"]["cagr"], split["out_of_sample"]["cagr"]
    if np.isfinite(ins) and np.isfinite(oos) and ins > 0 and oos < 0.5 * ins:
        flags.append(f"out-of-sample CAGR is less than half of in-sample ({oos * 100:.1f}% vs {ins * 100:.1f}%): possible overfitting")
    c2 = [r["cagr"] for r in costs]
    if c2[0] > 0 and c2[-1] < 0:
        flags.append("edge disappears at 4x costs: the result is fragile to trading costs")
    if twin["p_value"] > 0.1:
        flags.append(f"strategy is not clearly better than random portfolios (p={twin['p_value']:.2f})")
    if twin["strategy_cagr"] <= twin["twin_p50"]:
        verdict = "NOT BETTER THAN RANDOM. Do not trust this strategy."
    elif twin["p_value"] > 0.1:
        verdict = "NOT DISTINGUISHABLE FROM RANDOM at this sample size. Do not trust this strategy yet."
    elif flags:
        verdict = "BEATS RANDOM, BUT WITH WARNINGS. Treat the result as an upper bound."
    else:
        verdict = "BEATS RANDOM TWINS AND PASSES BASIC CHECKS. Still not proof: validate on new data."
    return Report(twin, costs, split, surv, flags, verdict)
