"""Run the whole Phase 1 data pipeline:

    uv run python -m advisor.data.pipeline

download (cached) -> clean price panel -> monthly features -> data summary
"""

import logging

from advisor.config import load_settings, load_universe, project_path
from advisor.data.clean import build_price_panel
from advisor.data.download import download_all
from advisor.data.summary import write_summary
from advisor.features.monthly import FEATURE_COLUMNS, compute_monthly_features, rebalance_dates

logger = logging.getLogger("advisor.pipeline")


def run() -> None:
    settings = load_settings()
    universe = load_universe(settings)
    raw_dir = project_path(settings["paths"]["raw_dir"])
    processed_dir = project_path(settings["paths"]["processed_dir"])
    reports_dir = project_path(settings["paths"]["reports_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    tickers = [stock["ticker"] for stock in universe]
    flagged = {stock["ticker"] for stock in universe if stock.get("corporate_action")}
    benchmark = settings["benchmark_ticker"]

    # 1. Download (skips anything already cached).
    statuses = download_all([benchmark] + tickers, settings["download_start"], raw_dir)
    failed = [t for t, s in statuses.items() if s == "failed"]
    if failed:
        logger.warning("Failed downloads: %s", failed)

    # 2. Clean price panel.
    prices, benchmark_close, excluded = build_price_panel(
        raw_dir, tickers, benchmark, flagged,
        settings["cleaning"]["max_ffill_days"], settings["cleaning"]["max_daily_move"],
    )
    prices.to_parquet(processed_dir / "prices_daily.parquet")
    benchmark_close.to_frame("Close").to_parquet(processed_dir / "benchmark_daily.parquet")
    excluded.to_csv(processed_dir / "excluded_tickers.csv", index=False)
    logger.info("Kept %d stocks, excluded %d", prices.shape[1], len(excluded))

    # 3. Monthly features.
    dates = rebalance_dates(prices.index)
    panel = compute_monthly_features(prices, dates, start=settings["feature_start"])
    n_missing = int(panel[FEATURE_COLUMNS].isna().sum().sum())
    if n_missing:
        raise ValueError(f"feature panel has {n_missing} missing values")
    panel.to_parquet(processed_dir / "features_monthly.parquet")
    logger.info("Feature panel: %d rows", len(panel))

    # 4. Summary report.
    md_path = write_summary(settings, len(tickers), prices, benchmark_close,
                            excluded, panel, reports_dir)
    logger.info("Wrote %s", md_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
