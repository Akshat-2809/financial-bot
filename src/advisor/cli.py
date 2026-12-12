"""Command-line advice from the trained RL agent.

    uv run advise --risk moderate
    uv run advise --risk moderate --models-dir models/quick

Uses the latest month-end in the feature panel and the profile's median-seed
model (by validation Sharpe). The investor is assumed to start from cash.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from advisor.config import load_settings, project_path
from advisor.features.monthly import FEATURE_COLUMNS
from advisor.features.standardise import zscore_across_stocks
from advisor.models.expected_return import fit_on_train
from advisor.rl.runs import load_runs, load_strategy, median_run

MIN_LISTED_WEIGHT = 0.01   # holdings below 1% are grouped into one line
DISCLAIMER = "Student project prototype. Not investment advice."

# Plain-English wording for each feature: (if z-score is high, if z-score is low)
FEATURE_WORDS = {
    "ret_1m": ("strong last-month return", "weak last-month return"),
    "ret_3m": ("strong 3-month momentum", "weak 3-month momentum"),
    "ret_6m": ("strong 6-month momentum", "weak 6-month momentum"),
    "ret_12m": ("strong 12-month momentum", "weak 12-month momentum"),
    "vol_3m": ("above-average volatility", "below-average volatility"),
    "rsi_14": ("high RSI (recently overbought)", "low RSI (recently oversold)"),
    "dist_ma200": ("trading above its 200-day average", "trading below its 200-day average"),
}


def explain(z_row: pd.Series, n: int = 2) -> str:
    """The n features with the largest |z-score|, in plain words."""
    top = z_row.abs().nlargest(n).index
    return ", ".join(FEATURE_WORDS[f][0 if z_row[f] > 0 else 1] for f in top)


def review_price(price: float, vol_3m: float) -> float:
    """Price about 2 monthly standard deviations below today's."""
    monthly_vol = vol_3m / np.sqrt(12)
    return price * (1 - 2 * monthly_vol)


def advice_lines(weights: pd.Series, expected: pd.Series, z: pd.DataFrame,
                 features: pd.DataFrame, prices: pd.Series) -> list[str]:
    lines = []
    listed = weights[weights >= MIN_LISTED_WEIGHT].sort_values(ascending=False)
    for ticker, w in listed.items():
        name = ticker.replace(".NS", "")
        floor = review_price(prices[ticker], features.loc[ticker, "vol_3m"])
        lines.append(
            f"Hold {w:.0%} in {name}: expected ~{expected[ticker]:+.1%} next month "
            f"(model estimate). Why: {explain(z.loc[ticker])}. "
            f"Review if price falls below ₹{floor:,.0f} (≈2 × monthly vol)."
        )
    rest = weights[weights < MIN_LISTED_WEIGHT]
    if len(rest):
        lines.append(f"Other {len(rest)} stocks: {rest.sum():.0%} combined (each below 1%).")
    lines.append(f"Cash: {1 - weights.sum():.0%}.")
    return lines


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Monthly portfolio advice from the RL agent.")
    parser.add_argument("--risk", choices=["conservative", "moderate", "aggressive"],
                        default="moderate")
    parser.add_argument("--models-dir", default=None, help="default: models/")
    parser.add_argument("--processed-dir", default=None, help="default: data/processed/")
    args = parser.parse_args(argv)

    settings = load_settings()
    models_dir = Path(args.models_dir) if args.models_dir else project_path(settings["models_dir"])
    processed = Path(args.processed_dir) if args.processed_dir else \
        project_path(settings["paths"]["processed_dir"])
    panel = pd.read_parquet(processed / "features_monthly.parquet")
    prices = pd.read_parquet(processed / "prices_daily.parquet")

    latest = panel.index.get_level_values("date").max()
    features = panel.loc[latest, FEATURE_COLUMNS]

    record = median_run(load_runs(models_dir, args.risk), "best_val_sharpe")
    strategy = load_strategy(record, models_dir, settings, "best")
    no_holdings = pd.Series(0.0, index=features.index)   # new investor: all cash
    weights = strategy.decide(latest, features, no_holdings)

    expected = fit_on_train(panel, settings).predict(features)
    z = zscore_across_stocks(features)

    print(f"Portfolio advice – risk profile: {args.risk} "
          f"(model {args.risk} seed {record['seed']}, data as of {latest.date()})")
    print()
    for line in advice_lines(weights, expected, z, features, prices.loc[latest]):
        print(line)
    print()
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
