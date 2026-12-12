"""Turn the raw per-ticker files into one clean price table.

Steps:
1. Use the benchmark's (^NSEI) dates as the NSE trading calendar.
2. Put every stock's adjusted close on that calendar.
3. Forward-fill short gaps (at most `max_ffill_days`); longer gaps stay missing.
4. Keep only stocks with a complete, clean history from the first trading day;
   every excluded stock gets a written reason.
"""

import pandas as pd

from advisor.data.download import load_raw

CORPORATE_ACTION = "corporate action / ticker change"
PRICE_JUMP = "price discontinuity (unadjusted corporate action or data error)"


def fill_short_gaps(series: pd.Series, max_gap: int) -> pd.Series:
    """Forward-fill runs of missing values that are at most `max_gap` long.

    Longer runs are left completely missing (pandas' ffill(limit=n) would
    instead fill the first n days of a long gap, which we do not want).
    """
    is_missing = series.isna()
    # Every missing value gets the id of the last real value before it.
    run_id = (~is_missing).cumsum()
    # Length of the missing run each value belongs to.
    run_length = is_missing.groupby(run_id).transform("sum")
    fill_here = is_missing & (run_length <= max_gap)
    return series.where(~fill_here, series.ffill())


def exclusion_reason(close: pd.Series, flagged: bool, max_daily_move: float) -> str | None:
    """Why a stock must be excluded, or None if it can be kept.

    `close` is the stock's adjusted close already aligned to the calendar and gap-filled.
    `flagged` is True if universe.yaml marks the ticker as a known demerger/rename.
    """
    first_day = close.index[0]
    if pd.isna(close.iloc[0]):
        if flagged:
            return f"{CORPORATE_ACTION}: no continuous history back to {first_day.date()}"
        return f"no price on first trading day of 2009 ({first_day.date()}): listed later"

    daily_move = close.pct_change().abs()
    if daily_move.max() > max_daily_move:
        jump = f"one-day move of {daily_move.max():.0%} on {daily_move.idxmax().date()}"
        if flagged:
            return f"{CORPORATE_ACTION}: unadjusted {jump}"
        return f"{PRICE_JUMP}: {jump}"

    missing = int(close.isna().sum())
    if missing > 0:
        return f"gap longer than allowed fill: {missing} trading days still missing"
    return None


def build_price_panel(raw_dir, tickers: list[str], benchmark: str,
                      flagged_tickers: set[str], max_ffill_days: int,
                      max_daily_move: float):
    """Build the clean wide price table.

    Returns (prices, benchmark_close, excluded):
      prices          DataFrame, index = trading days, one column per KEPT ticker
      benchmark_close Series of the benchmark's close on the same days
      excluded        DataFrame with columns [ticker, reason]
    """
    bench_raw = load_raw(benchmark, raw_dir)
    if bench_raw is None:
        raise FileNotFoundError(f"benchmark {benchmark} is not in the cache; cannot build calendar")
    benchmark_close = bench_raw["Close"].dropna()
    calendar = benchmark_close.index

    kept = {}
    excluded = []
    for ticker in tickers:
        raw = load_raw(ticker, raw_dir)
        if raw is None:
            excluded.append({"ticker": ticker, "reason": "download failed"})
            continue

        # reindex drops days that are not on the calendar and adds missing ones as NaN.
        close = raw["Close"].reindex(calendar)
        close = fill_short_gaps(close, max_ffill_days)

        reason = exclusion_reason(close, ticker in flagged_tickers, max_daily_move)
        if reason is None:
            kept[ticker] = close
        else:
            excluded.append({"ticker": ticker, "reason": reason})

    prices = pd.DataFrame(kept, index=calendar)
    prices.index.name = "Date"
    excluded = pd.DataFrame(excluded, columns=["ticker", "reason"])
    return prices, benchmark_close, excluded
