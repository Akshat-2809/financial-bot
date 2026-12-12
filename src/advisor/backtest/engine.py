"""Monthly backtester.

At each rebalance date t (in order):
  1. drifted  = weights left over from last month after prices moved
  2. target   = strategy.decide(t, features at t, drifted)
  3. turnover = sum |target - drifted|          (over stocks)
  4. cost     = turnover * cost_per_side
  5. gross    = sum target_i * fwd_return_1m_i + cash * rf_monthly
  6. net      = gross - cost                     (simple cost formula)
  7. drift: stock i ends the month at target_i * (1 + fwd_i) / (1 + gross)
Steps 3-7 live in portfolio_step(), which the RL environment also uses.

PERIOD RULE: a month belongs to the period in which its return is EARNED
(the next month-end, t+1). E.g. validation starts with the decision made on
2019-12-31, which earns January 2020's return.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from advisor.features.monthly import FEATURE_COLUMNS, TARGET_COLUMN
from advisor.strategies.base import Strategy, validate_weights


@dataclass
class BacktestResult:
    name: str
    returns_gross: pd.Series   # indexed by the month-end the return is earned
    returns_net: pd.Series
    weights: pd.DataFrame      # target weights, indexed by decision date
    turnover: pd.Series        # indexed by decision date
    costs: pd.Series           # indexed by decision date


def monthly_rate(annual_rate: float) -> float:
    """Convert an annual rate to the equivalent compounded monthly rate."""
    return (1 + annual_rate) ** (1 / 12) - 1


def portfolio_step(target: np.ndarray, drifted: np.ndarray, fwd: np.ndarray,
                   cost_per_side: float, rf_monthly: float):
    """One month of portfolio arithmetic. Shared by the backtester and the RL env
    so the two can never disagree.

    target, drifted, fwd: arrays over the stocks (same order).
    Returns (gross, net, turnover, cost, new_drifted).
    """
    turnover = np.abs(target - drifted).sum()
    cost = turnover * cost_per_side
    cash = 1 - target.sum()
    gross = (target * fwd).sum() + cash * rf_monthly
    net = gross - cost
    new_drifted = target * (1 + fwd) / (1 + gross)
    return gross, net, turnover, cost, new_drifted


def simulate(strategy: Strategy, panel: pd.DataFrame, decision_dates: pd.DatetimeIndex,
             earn_dates: pd.DatetimeIndex, cost_per_side: float,
             rf_monthly: float) -> BacktestResult:
    """Run the strategy over the given decision dates.

    decision_dates[k] is when weights are chosen; earn_dates[k] is the next
    month-end, when that month's return is earned.
    """
    tickers = panel.loc[decision_dates[0]].index
    drifted = pd.Series(0.0, index=tickers)  # start fully in cash

    gross_list, net_list, weight_rows, turnover_list, cost_list = [], [], [], [], []
    for date in decision_dates:
        features_at_t = panel.loc[date, FEATURE_COLUMNS]   # target column removed
        fwd = panel.loc[date, TARGET_COLUMN].reindex(tickers)

        target = strategy.decide(date, features_at_t, drifted.copy())
        validate_weights(target, tickers)
        target = target.reindex(tickers)

        gross, net, turnover, cost, new_drifted = portfolio_step(
            target.to_numpy(), drifted.to_numpy(), fwd.to_numpy(), cost_per_side, rf_monthly)
        drifted = pd.Series(new_drifted, index=tickers)

        gross_list.append(gross)
        net_list.append(net)
        weight_rows.append(target.rename(date))
        turnover_list.append(turnover)
        cost_list.append(cost)

    return BacktestResult(
        name=strategy.name,
        returns_gross=pd.Series(gross_list, index=earn_dates, name="gross"),
        returns_net=pd.Series(net_list, index=earn_dates, name="net"),
        weights=pd.DataFrame(weight_rows),
        turnover=pd.Series(turnover_list, index=decision_dates, name="turnover"),
        costs=pd.Series(cost_list, index=decision_dates, name="cost"),
    )


def period_dates(rebalance_dates: pd.DatetimeIndex, start, end):
    """Decision dates and earn dates for months whose return is earned in [start, end].

    end=None means "up to the latest date".
    """
    decisions = rebalance_dates[:-1]
    earns = rebalance_dates[1:]
    end = earns[-1] if end is None else pd.Timestamp(end)
    keep = (earns >= pd.Timestamp(start)) & (earns <= end)
    return decisions[keep], earns[keep]


def run_backtest(strategy: Strategy, panel: pd.DataFrame, period: str, settings: dict,
                 final_test: bool = False) -> BacktestResult:
    """Backtest one strategy on "train" or "validation".

    The test period is LOCKED: it raises unless final_test=True is passed.
    """
    if period == "test" and not final_test:
        raise PermissionError("The test period is locked. Call with final_test=True "
                              "only when explicitly told to 'run final test'.")
    if period not in settings["splits"]:
        raise ValueError(f"unknown period {period!r}")

    split = settings["splits"][period]
    all_dates = panel.index.get_level_values("date").unique().sort_values()
    decisions, earns = period_dates(all_dates, split["start"], split["end"])
    return simulate(strategy, panel, decisions, earns,
                    settings["cost_per_side"], monthly_rate(settings["risk_free_annual"]))


def benchmark_returns(benchmark_close: pd.Series, decision_dates, earn_dates) -> pd.Series:
    """Monthly price returns of the benchmark index (reference only: no costs,
    no cash, no dividends)."""
    start_prices = benchmark_close.loc[decision_dates].to_numpy()
    end_prices = benchmark_close.loc[earn_dates].to_numpy()
    return pd.Series(end_prices / start_prices - 1, index=earn_dates, name="^NSEI")
