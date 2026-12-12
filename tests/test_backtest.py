"""Tests for the backtest engine and the test-period guard."""

import numpy as np
import pandas as pd
import pytest

from advisor.backtest.engine import (
    benchmark_returns, monthly_rate, period_dates, run_backtest, simulate,
)
from advisor.features.monthly import (
    FEATURE_COLUMNS, TARGET_COLUMN, compute_monthly_features, rebalance_dates,
)
from advisor.strategies.base import Strategy
from advisor.strategies.baselines import EqualWeight
from tests.conftest import make_prices


def make_panel(fwd: dict[str, list[float]], n_months: int | None = None) -> pd.DataFrame:
    """Tiny hand-made panel: features are dummies, fwd_return_1m is given per ticker."""
    n_months = n_months or len(next(iter(fwd.values())))
    dates = pd.date_range("2015-01-31", periods=n_months, freq="ME")
    rows = []
    for i, date in enumerate(dates):
        for ticker, returns in fwd.items():
            row = {c: 0.1 for c in FEATURE_COLUMNS}
            row[TARGET_COLUMN] = returns[i]
            rows.append({"date": date, "ticker": ticker, **row})
    return pd.DataFrame(rows).set_index(["date", "ticker"])


def dates_of(panel):
    return panel.index.get_level_values("date").unique()


class FixedWeights(Strategy):
    """Returns the same weights every month (used for hand calculations)."""
    name = "Fixed"

    def __init__(self, weights: dict):
        self.weights = weights

    def decide(self, date, features_at_t, current_weights):
        return pd.Series(self.weights).reindex(features_at_t.index)


# ---------- hand calculations ----------

def test_zero_cost_equal_weight_equals_average_fwd_return():
    panel = make_panel({"A": [0.10, 0.02], "B": [-0.04, 0.05], "C": [0.01, -0.03]})
    d = dates_of(panel)
    result = simulate(EqualWeight(), panel, d, d + pd.offsets.MonthEnd(1),
                      cost_per_side=0.0, rf_monthly=0.0)
    assert result.returns_gross.iloc[0] == pytest.approx((0.10 - 0.04 + 0.01) / 3)
    assert result.returns_net.iloc[1] == pytest.approx((0.02 + 0.05 - 0.03) / 3)


def test_costs_reduce_net_return_by_turnover_times_cost():
    panel = make_panel({"A": [0.10, 0.02, 0.03], "B": [-0.04, 0.05, 0.00]})
    d = dates_of(panel)
    cost = 0.0015
    result = simulate(EqualWeight(), panel, d, d + pd.offsets.MonthEnd(1),
                      cost_per_side=cost, rf_monthly=0.005)
    expected = result.returns_gross.to_numpy() - result.turnover.to_numpy() * cost
    np.testing.assert_allclose(result.returns_net.to_numpy(), expected)
    np.testing.assert_allclose(result.costs.to_numpy(), result.turnover.to_numpy() * cost)
    assert result.turnover.iloc[0] == pytest.approx(1.0)  # initial buy from cash


def test_weight_drift_two_stocks():
    # Month 1: 60% A (+10%), 40% B (-20%), no cash.
    # gross = 0.6*0.10 + 0.4*(-0.20) = -0.02
    # drifted A = 0.6*1.10/0.98 = 0.673469..., B = 0.4*0.80/0.98 = 0.326530...
    # Month 2 target is 50/50 -> turnover = |0.5-0.673469| + |0.5-0.326531| = 0.346939
    class SixtyFortyThenHalf(Strategy):
        def __init__(self):
            self.seen = []

        def decide(self, date, features_at_t, current_weights):
            self.seen.append(current_weights)
            w = {"A": 0.6, "B": 0.4} if len(self.seen) == 1 else {"A": 0.5, "B": 0.5}
            return pd.Series(w)

    panel = make_panel({"A": [0.10, 0.0], "B": [-0.20, 0.0]})
    d = dates_of(panel)
    strategy = SixtyFortyThenHalf()
    result = simulate(strategy, panel, d, d + pd.offsets.MonthEnd(1), 0.0, 0.0)

    assert result.returns_gross.iloc[0] == pytest.approx(-0.02)
    drifted = strategy.seen[1]
    assert drifted["A"] == pytest.approx(0.6 * 1.10 / 0.98)
    assert drifted["B"] == pytest.approx(0.4 * 0.80 / 0.98)
    assert result.turnover.iloc[1] == pytest.approx(2 * (0.6 * 1.10 / 0.98 - 0.5))


def test_cash_earns_risk_free_and_drifts():
    # 50% in A (+4%), 50% cash at 1%/month -> gross = 0.02 + 0.005 = 0.025
    panel = make_panel({"A": [0.04, 0.0]})
    d = dates_of(panel)
    result = simulate(FixedWeights({"A": 0.5}), panel, d, d + pd.offsets.MonthEnd(1), 0.0, 0.01)
    assert result.returns_gross.iloc[0] == pytest.approx(0.025)
    # A drifts to 0.5*1.04/1.025 = 0.507317 -> turnover back to 0.5 = 0.007317
    assert result.turnover.iloc[1] == pytest.approx(0.5 * 1.04 / 1.025 - 0.5)


def test_monthly_rate():
    assert (1 + monthly_rate(0.065)) ** 12 == pytest.approx(1.065)


def test_invalid_weights_are_rejected():
    panel = make_panel({"A": [0.0], "B": [0.0]})
    d = dates_of(panel)
    for bad in ({"A": 0.7, "B": 0.7}, {"A": -0.1, "B": 0.5}, {"A": np.nan, "B": 0.5}):
        with pytest.raises(ValueError):
            simulate(FixedWeights(bad), panel, d, d + pd.offsets.MonthEnd(1), 0.0, 0.0)


# ---------- periods and the test-period guard ----------

@pytest.fixture
def synthetic_panel():
    prices = make_prices(tickers=[f"S{i:02d}" for i in range(15)])
    return compute_monthly_features(prices, rebalance_dates(prices.index), start="2010-01-01")


@pytest.fixture
def synthetic_settings():
    return {
        "splits": {
            "train": {"start": "2010-01-01", "end": "2010-12-31"},
            "validation": {"start": "2011-01-01", "end": "2011-12-31"},
            "test": {"start": "2012-01-01", "end": None},
        },
        "cost_per_side": 0.0015,
        "risk_free_annual": 0.065,
    }


def test_test_period_guard_raises(synthetic_panel, synthetic_settings):
    with pytest.raises(PermissionError):
        run_backtest(EqualWeight(), synthetic_panel, "test", synthetic_settings)


def test_test_period_runs_only_with_final_test_flag(synthetic_panel, synthetic_settings):
    # Synthetic data only: the real test period is never touched in tests.
    result = run_backtest(EqualWeight(), synthetic_panel, "test", synthetic_settings,
                          final_test=True)
    assert result.returns_net.index.min() >= pd.Timestamp("2012-01-01")


def test_period_assignment_by_earn_date(synthetic_panel, synthetic_settings):
    train = run_backtest(EqualWeight(), synthetic_panel, "train", synthetic_settings)
    val = run_backtest(EqualWeight(), synthetic_panel, "validation", synthetic_settings)

    # Validation's first decision is the last month-end of the train year...
    assert val.turnover.index[0] == pd.Timestamp("2010-12-31")
    # ...but every return it earns lies inside validation.
    assert val.returns_net.index.min() >= pd.Timestamp("2011-01-01")
    assert val.returns_net.index.max() <= pd.Timestamp("2011-12-31")
    assert len(val.returns_net) == 12
    # Train earns Feb..Dec 2010 (first decision Jan 2010) and never a 2011 return.
    assert len(train.returns_net) == 11
    assert train.returns_net.index.max() <= pd.Timestamp("2010-12-31")


def test_period_dates_with_open_end():
    dates = pd.date_range("2020-01-31", periods=5, freq="ME")
    decisions, earns = period_dates(dates, "2020-03-01", None)
    assert list(earns) == list(dates[2:])
    assert list(decisions) == list(dates[1:4])


def test_benchmark_returns():
    close = pd.Series([100.0, 110.0, 99.0],
                      index=pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"]))
    r = benchmark_returns(close, close.index[:2], close.index[1:])
    np.testing.assert_allclose(r.to_numpy(), [0.10, -0.10])
