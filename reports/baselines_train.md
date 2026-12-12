# Baseline strategies – train

First decision 2010-01-29, last return earned 2019-12-31 (119 monthly returns). All strategy returns are **net of costs**. 40 stocks.

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Avg monthly turnover | Total costs | % positive months |
|---|---|---|---|---|---|---|---|---|---|
| EqualWeight | 18.8% | 15.1% | 0.80 | 1.41 | -14.9% | 1.26 | 5.4% | 1.1% | 66.4% |
| BuyAndHold | 25.6% | 16.6% | 1.09 | 1.92 | -14.7% | 1.75 | 0.0% | 0.1% | 70.6% |
| Momentum | 23.4% | 16.3% | 0.99 | 1.73 | -17.6% | 1.33 | 47.6% | 8.6% | 66.4% |
| InverseVolatility | 18.2% | 14.5% | 0.80 | 1.39 | -14.1% | 1.29 | 10.4% | 2.0% | 65.5% |
| ^NSEI (price index, reference only) | 9.6% | 15.4% | 0.27 | 0.41 | -24.6% | 0.39 | – | – | 55.5% |

![Equity curves](equity_curves_train.png)

## Assumptions

- **Period assignment:** a month belongs to the period in which its return is *earned*. The decision at month-end t earns the return to month-end t+1, so e.g. validation starts with the decision made on 2019-12-31 (earning January 2020).
- **Simple cost formula:** net = gross − cost, with cost = turnover × 0.15% per side.
- **Entry cost:** the first rebalance (buying from all cash, turnover 1.0) is excluded from *average* monthly turnover but included in *total* costs.
- **No exit cost:** positions are left open at the end of the period.
- **Cash** earns 6.5% p.a. (approximate Indian 91-day T-bill), compounded monthly; the same rate is used for Sharpe and Sortino.
- **Total costs** = sum of each month's cost as a fraction of portfolio value.
- **^NSEI (price index, reference only):** month-end price returns only (no dividends, no costs); not a tradable strategy. EqualWeight is the fair benchmark.
