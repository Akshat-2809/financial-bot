# Baseline strategies – validation

First decision 2019-12-31, last return earned 2021-12-31 (24 monthly returns). All strategy returns are **net of costs**. 40 stocks.

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Avg monthly turnover | Total costs | % positive months |
|---|---|---|---|---|---|---|---|---|---|
| EqualWeight | 36.9% | 25.6% | 1.13 | 1.68 | -27.3% | 1.35 | 6.9% | 0.4% | 66.7% |
| BuyAndHold | 34.0% | 24.5% | 1.08 | 1.54 | -27.3% | 1.25 | 0.0% | 0.1% | 75.0% |
| Momentum | 28.0% | 25.2% | 0.87 | 1.17 | -25.9% | 1.08 | 49.0% | 1.8% | 70.8% |
| InverseVolatility | 36.5% | 24.8% | 1.14 | 1.70 | -26.7% | 1.37 | 11.9% | 0.6% | 70.8% |
| ^NSEI (price index, reference only) | 19.4% | 25.6% | 0.58 | 0.82 | -29.3% | 0.66 | – | – | 66.7% |

![Equity curves](equity_curves_validation.png)

## Assumptions

- **Period assignment:** a month belongs to the period in which its return is *earned*. The decision at month-end t earns the return to month-end t+1, so e.g. validation starts with the decision made on 2019-12-31 (earning January 2020).
- **Simple cost formula:** net = gross − cost, with cost = turnover × 0.15% per side.
- **Entry cost:** the first rebalance (buying from all cash, turnover 1.0) is excluded from *average* monthly turnover but included in *total* costs.
- **No exit cost:** positions are left open at the end of the period.
- **Cash** earns 6.5% p.a. (approximate Indian 91-day T-bill), compounded monthly; the same rate is used for Sharpe and Sortino.
- **Total costs** = sum of each month's cost as a fraction of portfolio value.
- **^NSEI (price index, reference only):** month-end price returns only (no dividends, no costs); not a tradable strategy. EqualWeight is the fair benchmark.
