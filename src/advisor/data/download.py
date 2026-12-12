"""Download daily price data from Yahoo Finance and cache it as parquet files.

One file per ticker: data/raw/<TICKER>.parquet. If the file already exists
the ticker is skipped, so the data is never downloaded twice.
"""

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2  # waits 2s, then 4s between attempts


def cache_path(raw_dir: Path, ticker: str) -> Path:
    """File name for a ticker. '^NSEI' -> 'NSEI.parquet' ('^' is awkward in file names)."""
    return Path(raw_dir) / f"{ticker.replace('^', '')}.parquet"


def fetch_from_yahoo(ticker: str, start: str) -> pd.DataFrame:
    """One call to yfinance. auto_adjust=True gives split/dividend adjusted OHLC."""
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    # yfinance returns two-level columns like ('Close', 'RELIANCE.NS'); keep the first level.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    return df[["Open", "High", "Low", "Close", "Volume"]]


def download_ticker(ticker: str, start: str, raw_dir: Path, sleep=time.sleep) -> str:
    """Download one ticker into the cache.

    Returns "cached" (file already there), "downloaded" or "failed".
    Never raises: failures are logged so the pipeline keeps going.
    """
    path = cache_path(raw_dir, ticker)
    if path.exists():
        return "cached"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            df = fetch_from_yahoo(ticker, start)
            if df.empty:
                raise ValueError("no data returned")
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path)
            return "downloaded"
        except Exception as error:  # network errors, empty data, ...
            logger.warning("%s attempt %d/%d failed: %s", ticker, attempt, MAX_ATTEMPTS, error)
            if attempt < MAX_ATTEMPTS:
                sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))

    logger.error("%s: giving up after %d attempts", ticker, MAX_ATTEMPTS)
    return "failed"


def download_all(tickers: list[str], start: str, raw_dir: Path) -> dict[str, str]:
    """Download every ticker. Returns {ticker: status}."""
    statuses = {}
    for ticker in tickers:
        statuses[ticker] = download_ticker(ticker, start, raw_dir)
        logger.info("%-15s %s", ticker, statuses[ticker])
    return statuses


def load_raw(ticker: str, raw_dir: Path) -> pd.DataFrame | None:
    """Read a cached ticker, or None if it is not in the cache."""
    path = cache_path(raw_dir, ticker)
    return pd.read_parquet(path) if path.exists() else None
