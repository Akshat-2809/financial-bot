"""Tests for the clean price panel."""

import numpy as np
import pandas as pd
import pytest

from advisor.data.clean import CORPORATE_ACTION, PRICE_JUMP, build_price_panel, fill_short_gaps
from tests.conftest import make_prices


def test_fill_short_gaps_fills_up_to_limit_only():
    s = pd.Series([1.0, np.nan, np.nan, np.nan, 2.0, np.nan, np.nan, np.nan, np.nan, 3.0])
    filled = fill_short_gaps(s, max_gap=3)
    # 3-day gap is filled with the last price
    assert filled.iloc[1:4].tolist() == [1.0, 1.0, 1.0]
    # 4-day gap stays COMPLETELY missing (not partly filled)
    assert filled.iloc[5:9].isna().all()
    assert filled.iloc[9] == 3.0


def test_fill_short_gaps_does_not_fill_before_first_price():
    s = pd.Series([np.nan, np.nan, 5.0, 6.0])
    assert fill_short_gaps(s, 3).iloc[:2].isna().all()


def save_close(raw_dir, ticker, close: pd.Series):
    """Write a fake raw file the way download.py would."""
    name = ticker.replace("^", "")
    close.to_frame("Close").to_parquet(raw_dir / f"{name}.parquet")


@pytest.fixture
def raw_dir(tmp_path):
    prices = make_prices(tickers=["IDX", "GOOD", "LATE", "DEMERGED", "JUMP", "FLAGJUMP", "GAPPY", "SHORTGAP"])
    save_close(tmp_path, "^NSEI", prices["IDX"])

    good = prices["GOOD"].copy()
    good.loc[pd.Timestamp("2010-03-06")] = 123.0  # a Saturday: not on the calendar
    save_close(tmp_path, "GOOD", good.sort_index())

    save_close(tmp_path, "LATE", prices["LATE"].loc["2011-01-01":])
    save_close(tmp_path, "DEMERGED", prices["DEMERGED"].loc["2011-01-01":])

    jump = prices["JUMP"].copy()
    jump.loc["2011-06-01":] *= 0.5  # -50% overnight, like an unadjusted demerger
    save_close(tmp_path, "JUMP", jump)
    flag_jump = prices["FLAGJUMP"].copy()
    flag_jump.loc["2011-06-01":] *= 0.5
    save_close(tmp_path, "FLAGJUMP", flag_jump)

    save_close(tmp_path, "GAPPY", prices["GAPPY"].drop(prices.index[100:110]))     # 10-day gap
    save_close(tmp_path, "SHORTGAP", prices["SHORTGAP"].drop(prices.index[100:103]))  # 3-day gap
    # "MISSING" has no file at all.
    return tmp_path


def test_build_price_panel(raw_dir):
    tickers = ["GOOD", "LATE", "DEMERGED", "JUMP", "FLAGJUMP", "GAPPY", "SHORTGAP", "MISSING"]
    prices, bench, excluded = build_price_panel(
        raw_dir, tickers, "^NSEI", flagged_tickers={"DEMERGED", "FLAGJUMP"},
        max_ffill_days=3, max_daily_move=0.35)

    assert list(prices.columns) == ["GOOD", "SHORTGAP"]
    assert prices.index.equals(bench.index)                 # benchmark calendar
    assert pd.Timestamp("2010-03-06") not in prices.index   # off-calendar day dropped
    assert not prices.isna().any().any()

    reasons = dict(zip(excluded.ticker, excluded.reason))
    assert reasons["LATE"].startswith("no price on first trading day of 2009")
    assert reasons["DEMERGED"].startswith(CORPORATE_ACTION)
    assert reasons["JUMP"].startswith(PRICE_JUMP)          # not flagged: generic wording
    assert reasons["FLAGJUMP"].startswith(CORPORATE_ACTION)  # flagged in universe.yaml
    assert "one-day move of 50%" in reasons["FLAGJUMP"]
    assert reasons["GAPPY"].startswith("gap longer than allowed fill")
    assert reasons["MISSING"] == "download failed"


def test_missing_benchmark_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_price_panel(tmp_path, ["GOOD"], "^NSEI", set(), 3, 0.35)
