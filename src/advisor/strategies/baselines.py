"""Simple baseline strategies to compare the RL agent against."""

import pandas as pd

from advisor.strategies.base import Strategy


class EqualWeight(Strategy):
    """1/N in every stock, rebalanced back to 1/N every month. The main fair benchmark."""
    name = "EqualWeight"

    def decide(self, date, features_at_t, current_weights):
        n = len(features_at_t)
        return pd.Series(1.0 / n, index=features_at_t.index)


class BuyAndHold(Strategy):
    """1/N at the start, then never trades: weights just drift with prices."""
    name = "BuyAndHold"

    def decide(self, date, features_at_t, current_weights):
        if current_weights.sum() == 0:  # first date: still all cash
            n = len(features_at_t)
            return pd.Series(1.0 / n, index=features_at_t.index)
        return current_weights.copy()   # keep the drifted weights = no trades


class Momentum(Strategy):
    """Equal weight in the top_n stocks by 12-1 month momentum.

    12-1 momentum = return over the last 12 months excluding the most recent
    month: (1 + ret_12m) / (1 + ret_1m) - 1. Skipping the last month avoids
    the well-known short-term reversal effect.
    """
    name = "Momentum"

    def __init__(self, top_n: int = 10):
        self.top_n = top_n

    def decide(self, date, features_at_t, current_weights):
        momentum = (1 + features_at_t["ret_12m"]) / (1 + features_at_t["ret_1m"]) - 1
        winners = momentum.nlargest(self.top_n).index
        weights = pd.Series(0.0, index=features_at_t.index)
        weights[winners] = 1.0 / self.top_n
        return weights


class InverseVolatility(Strategy):
    """Weights proportional to 1 / vol_3m: calmer stocks get more money."""
    name = "InverseVolatility"

    def decide(self, date, features_at_t, current_weights):
        inverse_vol = 1.0 / features_at_t["vol_3m"]
        return inverse_vol / inverse_vol.sum()


def all_baselines() -> list[Strategy]:
    return [EqualWeight(), BuyAndHold(), Momentum(), InverseVolatility()]
