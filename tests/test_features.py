"""Tests for the monthly features, especially NO LOOK-AHEAD."""

import numpy as np
import pandas as pd
import pytest

from advisor.features.monthly import (
    FEATURE_COLUMNS, TARGET_COLUMN, compute_monthly_features,
    get_training_rows, rebalance_dates,
)


@pytest.fixture
def panel(prices):
    return compute_monthly_features(prices, rebalance_dates(prices.index), start="2010-01-01")


# ---------- rebalance dates ----------

def test_rebalance_dates_are_trading_days_one_per_month(prices):
    dates = rebalance_dates(prices.index)
    assert dates.isin(prices.index).all()
    months = dates.to_period("M")
    assert months.is_unique
    # every month from the first to the last is present
    assert len(dates) == len(pd.period_range(months[0], months[-1], freq="M"))


def test_rebalance_date_is_last_trading_day_of_month(prices):
    dates = rebalance_dates(prices.index)
    for d in dates:
        same_month = prices.index[prices.index.to_period("M") == d.to_period("M")]
        assert d == same_month.max()
    # 2010-06-30 is a (fake) holiday, so June 2010 rebalances on the 29th
    assert pd.Timestamp("2010-06-29") in dates


def test_incomplete_last_month_is_dropped(prices):
    partial = prices.loc[:"2012-12-11"]
    assert rebalance_dates(partial.index)[-1] == pd.Timestamp("2012-11-30")
    assert rebalance_dates(prices.index)[-1] == pd.Timestamp("2012-12-31")


# ---------- no look-ahead ----------

@pytest.mark.parametrize("month", ["2010-01", "2010-06", "2011-03", "2011-12", "2012-07"])
def test_no_look_ahead(prices, month):
    """Features at month t must be identical on the full data and on data cut at t."""
    full_dates = rebalance_dates(prices.index)
    t = full_dates[full_dates.to_period("M") == pd.Period(month)][0]

    full = compute_monthly_features(prices, full_dates)
    truncated_prices = prices.loc[:t]
    truncated = compute_monthly_features(truncated_prices, full_dates[full_dates <= t])

    pd.testing.assert_frame_equal(full.loc[t, FEATURE_COLUMNS], truncated.loc[t, FEATURE_COLUMNS])


def test_changing_future_prices_does_not_change_features(prices):
    """Stronger check: scramble everything after t; features at t must not move."""
    dates = rebalance_dates(prices.index)
    t = dates[20]
    scrambled = prices.copy()
    scrambled.loc[scrambled.index > t] *= 3.7
    a = compute_monthly_features(prices, dates).loc[t, FEATURE_COLUMNS]
    b = compute_monthly_features(scrambled, dates).loc[t, FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(a, b)


# ---------- panel content ----------

def test_no_nans_in_features(panel):
    assert not panel[FEATURE_COLUMNS].isna().any().any()


def test_features_start_at_feature_start(panel):
    assert panel.index.get_level_values("date").min() == pd.Timestamp("2010-01-29")


def test_target_is_not_a_feature():
    assert TARGET_COLUMN == "fwd_return_1m"
    assert TARGET_COLUMN not in FEATURE_COLUMNS


def test_target_is_next_month_return(prices, panel):
    dates = rebalance_dates(prices.index)
    t, t_next = dates[15], dates[16]
    expected = prices.loc[t_next, "AAA"] / prices.loc[t, "AAA"] - 1
    assert panel.loc[(t, "AAA"), TARGET_COLUMN] == pytest.approx(expected)


def test_feature_values_by_hand(prices, panel):
    dates = rebalance_dates(prices.index)
    t = dates[24]
    p = prices["AAA"]
    row = panel.loc[(t, "AAA")]
    assert row["ret_1m"] == pytest.approx(p[t] / p[dates[23]] - 1)
    assert row["ret_12m"] == pytest.approx(p[t] / p[dates[12]] - 1)
    assert row["dist_ma200"] == pytest.approx(p[t] / p.loc[:t].iloc[-200:].mean() - 1)
    expected_vol = p.loc[:t].pct_change().iloc[-63:].std() * np.sqrt(252)
    assert row["vol_3m"] == pytest.approx(expected_vol)
    assert 0 <= row["rsi_14"] <= 100


def test_last_month_target_is_nan_and_training_rows_drop_it(prices, panel):
    last = panel.index.get_level_values("date").max()
    assert panel.loc[last, TARGET_COLUMN].isna().all()

    training = get_training_rows(panel)
    assert not training[TARGET_COLUMN].isna().any()
    assert last not in training.index.get_level_values("date")
    assert len(training) == len(panel) - prices.shape[1]  # exactly one month of rows dropped
