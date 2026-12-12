"""Checks on the REAL processed files. Skipped until the pipeline has been run.

Only train + validation data are used here: the test period is locked.
"""

import pandas as pd
import pytest

from advisor.config import load_settings, project_path
from advisor.features.monthly import (
    FEATURE_COLUMNS, TARGET_COLUMN, compute_monthly_features, rebalance_dates,
)

settings = load_settings()
processed = project_path(settings["paths"]["processed_dir"])
prices_file = processed / "prices_daily.parquet"
features_file = processed / "features_monthly.parquet"

pytestmark = pytest.mark.skipif(not features_file.exists(), reason="run the pipeline first")

VALIDATION_END = settings["splits"]["validation"]["end"]


@pytest.fixture(scope="module")
def prices():
    # Cut at the end of validation so the locked test period is never touched.
    return pd.read_parquet(prices_file).loc[:VALIDATION_END]


@pytest.fixture(scope="module")
def panel():
    p = pd.read_parquet(features_file)
    return p.loc[p.index.get_level_values("date") <= pd.Timestamp(VALIDATION_END)]


def test_kept_stocks_have_complete_prices(prices):
    assert prices.index[0] == pd.Timestamp("2009-01-02")  # first NSE trading day of 2009
    assert not prices.isna().any().any()


def test_no_nans_in_real_features(panel):
    assert not panel[FEATURE_COLUMNS].isna().any().any()
    assert panel.index.get_level_values("date").min().strftime("%Y-%m") == "2010-01"


def test_real_rebalance_dates(prices, panel):
    dates = panel.index.get_level_values("date").unique()
    assert dates.isin(prices.index).all()
    assert dates.to_period("M").is_unique


@pytest.mark.parametrize("month", ["2012-05", "2016-11", "2020-03"])
def test_no_look_ahead_on_real_data(prices, month):
    dates = rebalance_dates(prices.index)
    t = dates[dates.to_period("M") == pd.Period(month)][0]
    full = compute_monthly_features(prices, dates)
    cut = compute_monthly_features(prices.loc[:t], dates[dates <= t])
    pd.testing.assert_frame_equal(full.loc[t, FEATURE_COLUMNS], cut.loc[t, FEATURE_COLUMNS])


def test_target_column_kept_separate(panel):
    assert TARGET_COLUMN in panel.columns
    assert TARGET_COLUMN not in FEATURE_COLUMNS
