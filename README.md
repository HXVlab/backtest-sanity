# backtest-sanity

**Does your strategy beat luck?** A tiny, dependency-light (NumPy only) toolkit that stress-tests any backtest with the checks most people skip: a **random-portfolio twin**, **cost sensitivity**, an **in/out-of-sample split** and a **survivorship check**. One call, one honest verdict.

```text
Strategy CAGR:    0.3%   Sharpe 0.08   max DD  -17.7%
Random twins (25): p5   -8.5%  median   -2.7%  p95    3.0%
Strategy percentile vs twins: 84   (p-value 0.192)

FLAG: out-of-sample CAGR is less than half of in-sample: possible overfitting
FLAG: edge disappears at 4x costs: the result is fragile to trading costs
FLAG: strategy is not clearly better than random portfolios (p=0.19)

VERDICT: NOT DISTINGUISHABLE FROM RANDOM at this sample size. Do not trust this strategy yet.
```

*(Output of `python -m backtest_sanity`, a demo on clearly synthetic random-walk data: a momentum rule has no business beating random picks there, and the report says so.)*

## Why

Most backtests look great because they quietly cheat: dead companies are missing, costs are optimistic, parameters were tuned on the same data, and nobody asks the only question that matters: *would random picks from the same universe, with the same rules and costs, have done as well?* This package asks it for you.

## Install

```bash
pip install git+https://github.com/HXVlab/backtest-sanity
```

## Use

```python
import numpy as np
from backtest_sanity import sanity_report

# prices: 2-D array (periods x assets); NaN = not listed. Include delisted assets!
prices = np.load("prices.npy")

def select(hist, t):
    """Decide at the close of period t using hist = prices[:t+1] only. Return asset indices (equal weight)."""
    last, past = hist[-1], hist[-120]
    mom = np.where(~np.isnan(last) & ~np.isnan(past), last / past - 1, -np.inf)
    return np.argsort(mom)[::-1][:8]

report = sanity_report(prices, select, n_twins=25, rebalance=21, cost_bps=40)
print(report.to_text())
d = report.to_dict()      # JSON-friendly
```

### What it checks

| Check | What it tells you |
|---|---|
| **Random twin** | 25 random portfolios that pick the *same number* of assets from the *same eligible universe* at the *same rebalance dates* with the *same costs*. Gives your percentile and a p-value. |
| **Cost sensitivity** | CAGR at 0, 0.5x, 1x, 2x and 4x costs. An edge that dies at 2x costs is not an edge. |
| **In/out-of-sample** | CAGR of the first 70% vs the last 30% of the equity curve. Flags a collapse. |
| **Survivorship** | Share of assets that disappear before the end. Zero delistings = your result is probably inflated. |

The engine is intentionally small and strict: your `select(hist, t)` only ever sees `prices[:t+1]`, positions are held from `t` to `t+1`, costs are charged per side on traded notional, and an asset that turns `NaN` while held is **frozen at its last price** (a delisting is never turned into a gain).

## A real case study

The same method is used in [Argus](https://github.com/HXVlab/argus), a research toolkit for the Warsaw Stock Exchange. A 10k demo-account rule scored **CAGR +26.4% vs +14.0% for the WIG index** on 2018-2026 including 216 delisted companies, and ranked at the **100th percentile of 40 random portfolios** (random CAGR p5/p50/p95: -11.5% / -3.6% / +1.5%). Argus labels the number as inflated by repeated testing and in-sample weights, and checks it live on forward-test accounts. That is the spirit of this package: a good number is a hypothesis, not a result.

## Use it as a Claude Code skill

`skill/SKILL.md` teaches Claude Code to run these checks whenever you ask "is this strategy any good?". Copy the `skill/` folder to `~/.claude/skills/backtest-sanity/`.

## Limits

Equal-weight, long-only, periodic rebalancing; no leverage, shorting, taxes or intraday logic. A passing report is **not proof** of an edge: it only means the strategy survived the checks. Not investment advice.

## Develop

```bash
pip install -e .[test] && pytest
```

MIT licensed.
