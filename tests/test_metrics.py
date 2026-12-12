"""Metrics checked against hand-calculated values."""

import numpy as np
import pandas as pd
import pytest

from advisor.backtest import metrics


def test_cagr_constant_one_percent():
    r = pd.Series([0.01] * 12)
    assert metrics.cagr(r) == pytest.approx(1.01 ** 12 - 1)


def test_cagr_two_years():
    r = pd.Series([0.0] * 23 + [0.21])  # 1.21 after 2 years -> 10% a year
    assert metrics.cagr(r) == pytest.approx(0.10)


def test_max_drawdown():
    # Values: 1 -> 1.1 -> 0.55 -> 0.66. Peak 1.1, trough 0.55 -> -50%
    r = pd.Series([0.10, -0.50, 0.20])
    assert metrics.max_drawdown(r) == pytest.approx(-0.50)


def test_max_drawdown_counts_start_as_peak():
    # Values: 1 -> 0.9 -> 0.99: the fall from the starting 1.0 is -10%
    r = pd.Series([-0.10, 0.10])
    assert metrics.max_drawdown(r) == pytest.approx(-0.10)


def test_sharpe_hand_calculated():
    # rf = 0.5%/month, returns 2.5% and 0.5% -> excess 2% and 0%
    # mean = 0.01, sample std = sqrt(2 * 0.01^2 / 1) = 0.0141421
    # Sharpe = 0.01 / 0.0141421 * sqrt(12) = sqrt(0.5) * sqrt(12) = sqrt(6)
    r = pd.Series([0.025, 0.005])
    assert metrics.sharpe(r, rf_monthly=0.005) == pytest.approx(np.sqrt(6))


def test_sortino_hand_calculated():
    # rf = 0. Returns 3%, -1%, 2%, -2%.
    # mean excess = (0.03 - 0.01 + 0.02 - 0.02) / 4 = 0.005
    # downside over ALL 4 months: min(0, r)^2 = 0, 0.0001, 0, 0.0004
    #   mean = 0.0005 / 4 = 0.000125, downside dev = sqrt(0.000125) = 0.0111803
    # Sortino = 0.005 / 0.0111803 * sqrt(12) = sqrt(12/5) = 1.549193
    r = pd.Series([0.03, -0.01, 0.02, -0.02])
    assert metrics.sortino(r, rf_monthly=0.0) == pytest.approx(np.sqrt(12 / 5))

    # The WRONG method (std of only the negative months) gives something else.
    wrong = 0.005 / r[r < 0].std() * np.sqrt(12)
    assert metrics.sortino(r, 0.0) != pytest.approx(wrong)


def test_sortino_uses_risk_free_threshold():
    # rf = 1%: excess = 2%, -1%, 1%, -2% -> mean 0, so Sortino = 0
    r = pd.Series([0.03, 0.00, 0.02, -0.01])
    assert metrics.sortino(r, rf_monthly=0.01) == pytest.approx(0.0)


def test_volatility():
    r = pd.Series([0.02, 0.00])
    assert metrics.annual_volatility(r) == pytest.approx(np.sqrt(2 * 0.01 ** 2) * np.sqrt(12))


def test_calmar():
    r = pd.Series([0.10, -0.50, 0.20])
    assert metrics.calmar(r) == pytest.approx(metrics.cagr(r) / 0.50)


def test_summarise_turnover_excludes_first_but_costs_include_it():
    r = pd.Series([0.01, 0.02, 0.03])
    turnover = pd.Series([1.0, 0.2, 0.4])
    costs = turnover * 0.0015
    row = metrics.summarise(r, 0.0, turnover, costs)
    assert row["Avg monthly turnover"] == pytest.approx(0.3)
    assert row["Total costs"] == pytest.approx(1.6 * 0.0015)
    assert row["% positive months"] == pytest.approx(1.0)


def test_undefined_ratios_are_nan_not_errors():
    r = pd.Series([0.01, 0.02, 0.03])  # never falls, never below rf = 0
    assert np.isnan(metrics.sortino(r, 0.0))
    assert np.isnan(metrics.calmar(r))
