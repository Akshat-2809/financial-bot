"""Observation and action conversions shared by the RL environment and RLStrategy,
so training and backtesting see exactly the same inputs and outputs."""

import numpy as np


def build_observation(z_features: np.ndarray, drifted: np.ndarray) -> np.ndarray:
    """Flatten (n_stocks, n_features) z-scores and append the current weights.

    Layout: [z-scores of stock 1, ..., stock N, weights of N stocks, cash weight].
    """
    cash = 1.0 - drifted.sum()
    return np.concatenate([z_features.ravel(), drifted, [cash]]).astype(np.float32)


def observation_size(n_stocks: int, n_features: int) -> int:
    return n_stocks * n_features + n_stocks + 1


def scores_to_weights(scores: np.ndarray, max_stock_weight: float,
                      action_bound: float) -> np.ndarray:
    """Turn N+1 raw scores (N stocks + cash) into N stock weights.

    1. clip scores to [-action_bound, action_bound]
    2. softmax -> N+1 positive weights summing to 1
    3. cap each stock at max_stock_weight; the excess goes to cash
    Cash is whatever is left: 1 - sum(stock weights).
    """
    scores = np.clip(np.asarray(scores, dtype=np.float64), -action_bound, action_bound)
    exp = np.exp(scores - scores.max())   # subtract max for numerical safety
    weights = exp / exp.sum()
    stocks = weights[:-1]                 # last entry is cash
    return np.minimum(stocks, max_stock_weight)
