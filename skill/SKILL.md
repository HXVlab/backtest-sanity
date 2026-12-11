---
name: backtest-sanity
description: Stress-test a trading backtest or strategy idea before believing it. Use whenever the user shows a backtest, a strategy result, a CAGR or Sharpe number, or asks "is this strategy any good / does it beat random / is it overfit / will it work live", even if they do not mention random portfolios. Runs a random-portfolio twin test, cost sensitivity, in/out-of-sample split and a survivorship check, then gives an honest verdict.
---

# backtest-sanity

Never trust a backtest number on its own. Run the checks first.

## Steps
1. Make sure `backtest-sanity` is installed (`pip install git+https://github.com/HXVlab/backtest-sanity`).
2. Get the user's price data as a 2-D NumPy array (periods x assets, NaN where an asset is not listed). Ask whether delisted/dead assets are included; if not, say the result is probably inflated and say how to add them.
3. Express the strategy as `select(hist, t) -> asset indices`, equal weight, using only `hist = prices[:t+1]` (never future rows). If the user's rule needs fundamentals or signals, precompute them aligned to the price array and read them at row `t` only.
4. Run `sanity_report(prices, select, n_twins=25, rebalance=<their rebalance>, cost_bps=<realistic one-side cost>)` and print `report.to_text()`.
5. Explain the verdict in plain words: where the strategy ranks among random twins, what dies at higher costs, whether out-of-sample collapses, whether survivorship is handled.

## Rules for the explanation
- A strategy that is not clearly above the random twins (p > 0.1) is "not distinguishable from random", whatever its CAGR is.
- Report percentile and p-value, not just CAGR.
- A passing report is not proof. Suggest forward testing on new data and keeping score of recommendations after the fact.
- Do not promise profits. Not investment advice.
