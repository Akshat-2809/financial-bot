# RL Financial Advisor Bot (CM3070 prototype)

Monthly portfolio advisor for Nifty 50 stocks. Phase 1 = data pipeline.

```bash
uv sync                                   # install dependencies
uv run python -m advisor.data.pipeline    # download (cached) -> clean -> features -> report
uv run pytest                             # run tests
```

Outputs: `data/processed/` (prices_daily, features_monthly, excluded_tickers) and
`reports/data_summary.md`. Delete `data/raw/` to force a fresh download.
