"""Gymnasium environment: one step = one monthly rebalance.

Observation: z-scored features of every stock at date t + current drifted weights.
Action:      N+1 scores -> softmax -> weights (20% cap per stock, excess to cash).
Transition:  portfolio_step() from the backtester (shared code, same formulas).
Reward:      log(1 + net) - lambda * min(0, net - rf_monthly)^2

fwd_return_1m is only used INSIDE step() to compute the result of the action;
it is never part of an observation.
"""

import gymnasium as gym
import numpy as np
import pandas as pd

from advisor.backtest.engine import monthly_rate, period_dates, portfolio_step
from advisor.features.monthly import FEATURE_COLUMNS, TARGET_COLUMN
from advisor.features.standardise import zscore_across_stocks
from advisor.rl.spaces import build_observation, observation_size, scores_to_weights


def reward_function(net_return: float, rf_monthly: float, risk_lambda: float) -> float:
    downside = min(0.0, net_return - rf_monthly)
    return float(np.log1p(net_return) - risk_lambda * downside ** 2)


class PortfolioEnv(gym.Env):

    def __init__(self, panel: pd.DataFrame, decision_dates: pd.DatetimeIndex,
                 earn_dates: pd.DatetimeIndex, cost_per_side: float, rf_monthly: float,
                 risk_lambda: float, episode_months: int = 24,
                 max_stock_weight: float = 0.20, action_bound: float = 5.0):
        super().__init__()
        self.tickers = list(panel.loc[decision_dates[0]].index)
        self.cost_per_side = cost_per_side
        self.rf_monthly = rf_monthly
        self.risk_lambda = risk_lambda
        self.episode_months = episode_months
        self.max_stock_weight = max_stock_weight
        self.action_bound = action_bound
        self.n_months = len(decision_dates)
        self.dates = decision_dates

        # Precompute everything as numpy arrays (fast steps).
        # Observations exist for every decision date plus the final earn date
        # (the observation seen after the last step of an episode).
        obs_dates = list(decision_dates) + [earn_dates[-1]]
        self.z = np.stack([
            zscore_across_stocks(panel.loc[d, FEATURE_COLUMNS].reindex(self.tickers)).to_numpy()
            for d in obs_dates
        ])
        # Returns earned after each decision: used only to score actions.
        self._fwd = np.stack([panel.loc[d, TARGET_COLUMN].reindex(self.tickers).to_numpy()
                              for d in decision_dates])

        n = len(self.tickers)
        size = observation_size(n, len(FEATURE_COLUMNS))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-action_bound, action_bound, shape=(n + 1,),
                                           dtype=np.float32)

    def _observation(self) -> np.ndarray:
        return build_observation(self.z[self.month], self.drifted)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "start" in options:
            self.start = int(options["start"])
        else:
            self.start = int(self.np_random.integers(0, self.n_months))
        self.end = min(self.start + self.episode_months, self.n_months)  # cut at period end
        self.month = self.start
        self.drifted = np.zeros(len(self.tickers))  # every episode starts in cash
        return self._observation(), {}

    def step(self, action):
        weights = scores_to_weights(action, self.max_stock_weight, self.action_bound)
        gross, net, turnover, cost, self.drifted = portfolio_step(
            weights, self.drifted, self._fwd[self.month], self.cost_per_side, self.rf_monthly)
        reward = reward_function(net, self.rf_monthly, self.risk_lambda)
        info = {"date": self.dates[self.month], "net": net, "gross": gross,
                "turnover": turnover, "cost": cost, "weights": weights}

        self.month += 1
        truncated = self.month >= self.end
        return self._observation(), reward, False, truncated, info


def make_env(panel: pd.DataFrame, settings: dict, profile: str,
             period: str = "train") -> PortfolioEnv:
    """Environment over one period. Only 'train' (or 'validation') is allowed."""
    if period == "test":
        raise PermissionError("The test period is locked.")
    split = settings["splits"][period]
    all_dates = panel.index.get_level_values("date").unique().sort_values()
    decisions, earns = period_dates(all_dates, split["start"], split["end"])
    rl = settings["rl"]
    return PortfolioEnv(
        panel, decisions, earns,
        cost_per_side=settings["cost_per_side"],
        rf_monthly=monthly_rate(settings["risk_free_annual"]),
        risk_lambda=settings["risk_profiles"][profile],
        episode_months=rl["episode_months"],
        max_stock_weight=rl["max_stock_weight"],
        action_bound=rl["action_bound"],
    )
