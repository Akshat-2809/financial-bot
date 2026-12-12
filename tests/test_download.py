"""Download + cache tests. yfinance is replaced by a fake, so no internet is used."""

import pandas as pd

from advisor.data import download
from tests.conftest import make_prices


def fake_ohlcv(ticker, start):
    close = make_prices(start="2009-01-01", end="2009-03-31", tickers=["X"])["X"]
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1000})


def test_second_run_does_not_redownload(tmp_path, monkeypatch):
    calls = []

    def counting_fetch(ticker, start):
        calls.append(ticker)
        return fake_ohlcv(ticker, start)

    monkeypatch.setattr(download, "fetch_from_yahoo", counting_fetch)
    tickers = ["AAA.NS", "BBB.NS", "^NSEI"]

    first = download.download_all(tickers, "2009-01-01", tmp_path)
    assert set(first.values()) == {"downloaded"}
    assert len(calls) == 3
    assert (tmp_path / "NSEI.parquet").exists()  # '^' removed from file name

    second = download.download_all(tickers, "2009-01-01", tmp_path)
    assert set(second.values()) == {"cached"}
    assert len(calls) == 3  # no new downloads


def test_retries_then_succeeds(tmp_path, monkeypatch):
    attempts = []

    def flaky_fetch(ticker, start):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("temporary network problem")
        return fake_ohlcv(ticker, start)

    monkeypatch.setattr(download, "fetch_from_yahoo", flaky_fetch)
    waits = []
    status = download.download_ticker("AAA.NS", "2009-01-01", tmp_path, sleep=waits.append)
    assert status == "downloaded"
    assert len(attempts) == 3
    assert waits == [2, 4]  # exponential backoff


def test_failure_is_logged_not_raised(tmp_path, monkeypatch, caplog):
    def broken_fetch(ticker, start):
        raise ConnectionError("down")

    monkeypatch.setattr(download, "fetch_from_yahoo", broken_fetch)
    status = download.download_ticker("AAA.NS", "2009-01-01", tmp_path, sleep=lambda s: None)
    assert status == "failed"
    assert not (tmp_path / "AAA.NS.parquet").exists()
    assert "giving up" in caplog.text


def test_empty_data_counts_as_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "fetch_from_yahoo", lambda t, s: pd.DataFrame())
    status = download.download_ticker("AAA.NS", "2009-01-01", tmp_path, sleep=lambda s: None)
    assert status == "failed"
