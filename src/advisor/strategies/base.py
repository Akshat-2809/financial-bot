"""The interface every strategy uses, including the RL agent in Phase 3.

At each rebalance date t the backtester calls

    weights = strategy.decide(date, features_at_t, current_weights)

- features_at_t:   DataFrame, one row per ticker, FEATURE_COLUMNS only
                   (the target fwd_return_1m is removed before the call).
- current_weights: Series of the drifted weights just before rebalancing
                   (all zero at the first date: the portfolio is all cash).
- returns:         Series of target weights, long-only, each >= 0, sum <= 1.
                   Whatever is not invested (1 - sum) is held as cash.

A strategy that needs older history must remember it itself from earlier
calls; it is never given rows from the future.
"""

import pandas as pd

TOLERANCE = 1e-9  # allowance for floating-point rounding


class Strategy:
    name = "Strategy"

    def decide(self, date: pd.Timestamp, features_at_t: pd.DataFrame,
               current_weights: pd.Series) -> pd.Series:
        raise NotImplementedError


def validate_weights(weights: pd.Series, tickers: pd.Index) -> None:
    """Raise ValueError if weights break the rules of the interface."""
    if not weights.index.sort_values().equals(tickers.sort_values()):
        raise ValueError("weights must have exactly one entry per ticker")
    if weights.isna().any():
        raise ValueError("weights contain NaN")
    if (weights < -TOLERANCE).any():
        raise ValueError("weights must be >= 0 (long-only)")
    if weights.sum() > 1 + TOLERANCE:
        raise ValueError(f"weights sum to {weights.sum():.6f} > 1")
