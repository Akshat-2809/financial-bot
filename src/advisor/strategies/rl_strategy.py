"""Wrap a trained PPO model as a normal Strategy, so it runs through the
unchanged Phase 2 backtester."""

import pandas as pd

from advisor.features.standardise import zscore_across_stocks
from advisor.rl.spaces import build_observation, scores_to_weights
from advisor.strategies.base import Strategy


class RLStrategy(Strategy):

    def __init__(self, model, tickers: list[str], max_stock_weight: float = 0.20,
                 action_bound: float = 5.0, name: str = "RL"):
        self.model = model
        self.tickers = list(tickers)   # the stock order the model was trained with
        self.max_stock_weight = max_stock_weight
        self.action_bound = action_bound
        self.name = name

    def decide(self, date, features_at_t, current_weights):
        z = zscore_across_stocks(features_at_t.reindex(self.tickers)).to_numpy()
        drifted = current_weights.reindex(self.tickers).fillna(0.0).to_numpy()
        observation = build_observation(z, drifted)
        scores, _ = self.model.predict(observation, deterministic=True)
        weights = scores_to_weights(scores, self.max_stock_weight, self.action_bound)
        return pd.Series(weights, index=self.tickers).reindex(features_at_t.index)
