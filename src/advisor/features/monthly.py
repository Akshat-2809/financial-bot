"""Monthly features for every stock at every rebalance date.

NO LOOK-AHEAD: every feature at date t uses prices up to and including t only.
All rolling windows look backwards, and month-based returns compare t with an
EARLIER month-end. The only forward-looking column is the target
`fwd_return_1m`, which is never part of FEATURE_COLUMNS.
"""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1m", "ret_3m", "ret_6m", "ret_12m",
    "vol_3m", "rsi_14", "dist_ma200",
]
TARGET_COLUMN = "fwd_return_1m"

TRADING_DAYS_PER_YEAR = 252
VOL_WINDOW = 63      # about 3 months of trading days
RSI_WINDOW = 14
MA_WINDOW = 200


def rebalance_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of every month in the calendar.

    The final month is dropped if it is not finished yet, i.e. the data does
    not reach that month's last weekday (Mon-Fri). Example: data ending on
    2026-12-11 means December 2026 is incomplete, so it gets no rebalance date.
    """
    calendar = pd.DatetimeIndex(calendar)
    months = calendar.to_period("M")
    last_days = calendar.to_series().groupby(months).max()

    last_month_final_weekday = last_days.index[-1].to_timestamp(how="end").normalize()
    while last_month_final_weekday.weekday() >= 5:  # Saturday/Sunday
        last_month_final_weekday -= pd.Timedelta(days=1)
    if calendar[-1] < last_month_final_weekday:
        last_days = last_days.iloc[:-1]

    return pd.DatetimeIndex(last_days.values, name="date")


def rsi(prices: pd.DataFrame, window: int = RSI_WINDOW) -> pd.DataFrame:
    """Relative Strength Index with Wilder's smoothing (alpha = 1/window)."""
    change = prices.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def compute_monthly_features(prices: pd.DataFrame, dates: pd.DatetimeIndex,
                             start: str | None = None) -> pd.DataFrame:
    """Build the monthly panel.

    prices: wide daily adjusted close (rows = trading days, columns = tickers).
    dates:  rebalance dates (from rebalance_dates()).
    start:  drop rows before this date (the warm-up period).

    Returns a long DataFrame indexed by (date, ticker) with FEATURE_COLUMNS
    plus TARGET_COLUMN.
    """
    daily_returns = prices.pct_change()

    # Daily-based features: computed on every day with backward-looking
    # windows, then read off at the rebalance dates.
    vol_3m = daily_returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    dist_ma200 = prices / prices.rolling(MA_WINDOW, min_periods=MA_WINDOW).mean() - 1
    rsi_14 = rsi(prices)

    # Month-based returns: compare this month-end's price with an earlier one.
    month_end_prices = prices.loc[dates]
    wide = {
        "ret_1m": month_end_prices / month_end_prices.shift(1) - 1,
        "ret_3m": month_end_prices / month_end_prices.shift(3) - 1,
        "ret_6m": month_end_prices / month_end_prices.shift(6) - 1,
        "ret_12m": month_end_prices / month_end_prices.shift(12) - 1,
        "vol_3m": vol_3m.loc[dates],
        "rsi_14": rsi_14.loc[dates],
        "dist_ma200": dist_ma200.loc[dates],
        # TARGET: the NEXT month's return. Uses future data on purpose;
        # it is the reward input and must never be used as a feature.
        TARGET_COLUMN: month_end_prices.shift(-1) / month_end_prices - 1,
    }

    # Wide (date x ticker) tables -> one long table with a (date, ticker) index.
    panel = pd.DataFrame({name: table.stack(future_stack=True) for name, table in wide.items()})
    panel.index.names = ["date", "ticker"]

    if start is not None:
        panel = panel.loc[panel.index.get_level_values("date") >= pd.Timestamp(start)]
    return panel


def get_training_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """Rows that can be learned from: drop rows whose target is unknown
    (the latest month-end has no next month yet)."""
    return panel.dropna(subset=[TARGET_COLUMN])
