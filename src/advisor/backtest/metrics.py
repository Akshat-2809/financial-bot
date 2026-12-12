"""Performance metrics from a series of MONTHLY returns."""

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate."""
    growth = (1 + returns).prod()
    return growth ** (MONTHS_PER_YEAR / len(returns)) - 1


def annual_volatility(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(MONTHS_PER_YEAR)


def sharpe(returns: pd.Series, rf_monthly: float) -> float:
    """Annualised Sharpe ratio of returns in excess of the risk-free rate."""
    excess = returns - rf_monthly
    return excess.mean() / excess.std() * np.sqrt(MONTHS_PER_YEAR)


def sortino(returns: pd.Series, rf_monthly: float) -> float:
    """Annualised Sortino ratio.

    Downside deviation is computed over ALL months: months above the
    risk-free rate count as 0, so they still lower the average.
    """
    excess = returns - rf_monthly
    downside_dev = np.sqrt((np.minimum(0, excess) ** 2).mean())
    if downside_dev == 0:
        return np.nan  # no month below the risk-free rate: not defined
    return excess.mean() / downside_dev * np.sqrt(MONTHS_PER_YEAR)


def equity_curve(returns: pd.Series) -> pd.Series:
    """Value of 1 rupee invested, after each month (starting value 1 not included)."""
    return (1 + returns).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from a previous peak, as a negative number (e.g. -0.35).

    The starting value of 1.0 counts as a peak.
    """
    curve = np.concatenate([[1.0], equity_curve(returns).to_numpy()])
    running_peak = np.maximum.accumulate(curve)
    return (curve / running_peak - 1).min()


def calmar(returns: pd.Series) -> float:
    drawdown = max_drawdown(returns)
    if drawdown == 0:
        return np.nan  # never fell: not defined
    return cagr(returns) / abs(drawdown)


def summarise(returns: pd.Series, rf_monthly: float,
              turnover: pd.Series | None = None, costs: pd.Series | None = None) -> dict:
    """All metrics in one dict.

    Average turnover EXCLUDES the first rebalance (the initial buy from cash);
    total costs INCLUDE it.
    """
    row = {
        "CAGR": cagr(returns),
        "Volatility": annual_volatility(returns),
        "Sharpe": sharpe(returns, rf_monthly),
        "Sortino": sortino(returns, rf_monthly),
        "Max drawdown": max_drawdown(returns),
        "Calmar": calmar(returns),
        "Avg monthly turnover": turnover.iloc[1:].mean() if turnover is not None else np.nan,
        "Total costs": costs.sum() if costs is not None else np.nan,
        "% positive months": (returns > 0).mean(),
    }
    return row


def bootstrap_sharpe_difference(returns_a: pd.Series, returns_b: pd.Series, rf_monthly: float,
                                n_resamples: int = 10_000, seed: int = 0) -> dict:
    """Paired bootstrap of Sharpe(a) - Sharpe(b).

    Months are resampled WITH replacement; the same months are drawn for both
    strategies, so their month-by-month pairing is kept.
    p_value (one-sided) = share of resamples where the difference is <= 0,
    i.e. evidence that a is NOT better than b.
    """
    a = returns_a.to_numpy() - rf_monthly
    b = returns_b.to_numpy() - rf_monthly
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_resamples, len(a)))

    def sharpe_rows(x):
        return x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(MONTHS_PER_YEAR)

    diffs = sharpe_rows(a[idx]) - sharpe_rows(b[idx])
    return {
        "observed": sharpe(returns_a, rf_monthly) - sharpe(returns_b, rf_monthly),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value": float((diffs <= 0).mean()),
        "n_months": len(a),
        "n_resamples": n_resamples,
    }
