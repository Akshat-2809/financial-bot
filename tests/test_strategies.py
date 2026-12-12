"""Baseline strategies: valid weights and no access to future data."""

import numpy as np
import pandas as pd
import pytest

from advisor.backtest.engine import simulate
from advisor.features.monthly import TARGET_COLUMN, compute_monthly_features, rebalance_dates
from advisor.strategies.base import validate_weights
from advisor.strategies.baselines import (
    BuyAndHold, EqualWeight, InverseVolatility, Momentum, all_baselines,
)
from tests.conftest import make_prices

TICKERS = [f"S{i:02d}" for i in range(15)]


@pytest.fixture
def panel():
    prices = make_prices(tickers=TICKERS, seed=3)
    p = compute_monthly_features(prices, rebalance_dates(prices.index), start="2010-01-01")
    return p.dropna(subset=[TARGET_COLUMN])  # last month has no target


def run(strategy, panel):
    d = panel.index.get_level_values("date").unique()
    return simulate(strategy, panel, d, d + pd.offsets.MonthEnd(1), 0.0015, 0.005)


@pytest.mark.parametrize("strategy", all_baselines(), ids=lambda s: s.name)
def test_weights_valid_at_every_date(strategy, panel):
    result = run(strategy, panel)
    for _, weights in result.weights.iterrows():
        validate_weights(weights, pd.Index(TICKERS))
        assert (weights >= 0).all() and weights.sum() <= 1 + 1e-9
        assert not weights.isna().any()


@pytest.mark.parametrize("strategy", [EqualWeight(), Momentum(), InverseVolatility()],
                         ids=lambda s: s.name)
def test_scrambling_all_targets_does_not_change_weights(strategy, panel):
    """These strategies use only features, so fwd_return_1m must not matter at all."""
    scrambled = panel.copy()
    rng = np.random.default_rng(1)
    scrambled[TARGET_COLUMN] = rng.normal(0, 0.2, len(scrambled))
    pd.testing.assert_frame_equal(run(strategy, panel).weights, run(strategy, scrambled).weights)


@pytest.mark.parametrize("strategy_class", [EqualWeight, BuyAndHold, Momentum, InverseVolatility])
def test_future_targets_do_not_change_past_weights(strategy_class, panel):
    """Changing fwd_return_1m from month t onwards must leave weights up to t unchanged.

    (BuyAndHold's weights legitimately depend on PAST returns through drift.)
    """
    dates = panel.index.get_level_values("date").unique()
    t = dates[10]
    changed = panel.copy()
    future = changed.index.get_level_values("date") >= t
    changed.loc[future, TARGET_COLUMN] = 0.5

    original = run(strategy_class(), panel).weights.loc[:t]
    after = run(strategy_class(), changed).weights.loc[:t]
    pd.testing.assert_frame_equal(original, after)


def test_strategy_never_receives_target_column(panel):
    seen_columns = []

    class Spy(EqualWeight):
        def decide(self, date, features_at_t, current_weights):
            seen_columns.append(set(features_at_t.columns))
            return super().decide(date, features_at_t, current_weights)

    run(Spy(), panel)
    assert all(TARGET_COLUMN not in cols for cols in seen_columns)


def test_equal_weight_is_one_over_n(panel):
    w = run(EqualWeight(), panel).weights
    np.testing.assert_allclose(w.to_numpy(), 1 / len(TICKERS))


def test_buy_and_hold_trades_only_once(panel):
    result = run(BuyAndHold(), panel)
    assert result.turnover.iloc[0] == pytest.approx(1.0)
    np.testing.assert_allclose(result.turnover.iloc[1:].to_numpy(), 0.0, atol=1e-12)


def test_momentum_picks_top_ten_by_12_minus_1():
    features = pd.DataFrame({"ret_12m": np.linspace(-0.5, 1.0, 15),
                             "ret_1m": np.zeros(15)}, index=TICKERS)
    # Give the best 12m stock a huge last month: its 12-1 momentum drops to the bottom.
    features.loc["S14", "ret_1m"] = 2.0
    w = Momentum().decide(None, features, pd.Series(0.0, index=TICKERS))
    assert (w > 0).sum() == 10
    assert w["S14"] == 0
    assert w.sum() == pytest.approx(1.0)
    assert w[["S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12", "S13"]].eq(0.1).all()


def test_inverse_volatility_weights():
    features = pd.DataFrame({"vol_3m": [0.1, 0.2, 0.4]}, index=["A", "B", "C"])
    w = InverseVolatility().decide(None, features, pd.Series(0.0, index=features.index))
    # 1/vol = 10, 5, 2.5 -> total 17.5
    np.testing.assert_allclose(w.to_numpy(), [10 / 17.5, 5 / 17.5, 2.5 / 17.5])
