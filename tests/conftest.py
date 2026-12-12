"""Shared test data: small synthetic price tables (no internet needed)."""

import numpy as np
import pandas as pd
import pytest


def make_prices(start="2009-01-01", end="2012-12-31", tickers=("AAA", "BBB", "CCC"), seed=0):
    """Random-walk prices on weekdays. A few weekdays are removed to act as holidays."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    # Fake holidays, including a month-end (2010-06-30 is a Wednesday).
    holidays = pd.DatetimeIndex(["2009-08-14", "2010-06-30", "2011-03-02"])
    days = days.difference(holidays)
    returns = rng.normal(0.0004, 0.015, size=(len(days), len(tickers)))
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(prices, index=pd.DatetimeIndex(days, name="Date"), columns=list(tickers))


@pytest.fixture
def prices():
    return make_prices()
