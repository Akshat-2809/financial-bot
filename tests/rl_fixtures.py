"""Small synthetic panel + settings shared by the Phase 3 tests."""

import pandas as pd

from advisor.features.monthly import compute_monthly_features, rebalance_dates
from tests.conftest import make_prices

TICKERS = ["A.NS", "B.NS", "C.NS", "D.NS", "E.NS", "F.NS"]


def synthetic_prices() -> pd.DataFrame:
    return make_prices(tickers=TICKERS, seed=7)


def synthetic_panel() -> pd.DataFrame:
    prices = synthetic_prices()
    return compute_monthly_features(prices, rebalance_dates(prices.index), start="2010-01-01")


def synthetic_settings(**rl_overrides) -> dict:
    rl = {
        "episode_months": 12, "max_stock_weight": 0.20, "action_bound": 5.0,
        "n_envs": 2, "total_timesteps": 256, "eval_every": 128, "patience": 2,
        "seeds": {"moderate": [0]},
        "ppo": {"learning_rate": 3e-4, "n_steps": 64, "batch_size": 32, "n_epochs": 2,
                "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.0,
                "net_arch": [16, 16]},
    }
    rl.update(rl_overrides)
    return {
        "splits": {
            "train": {"start": "2010-01-01", "end": "2011-12-31"},
            "validation": {"start": "2012-01-01", "end": "2012-11-30"},
            "test": {"start": "2012-12-01", "end": None},
        },
        "cost_per_side": 0.0015,
        "risk_free_annual": 0.065,
        "risk_profiles": {"conservative": 10, "moderate": 4, "aggressive": 1},
        "rl": rl,
    }
