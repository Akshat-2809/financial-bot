# RL Financial Advisor Bot (CM3070 prototype)

Monthly portfolio advisor for Nifty 50 stocks. A PPO reinforcement-learning agent
(stable-baselines3) chooses portfolio weights each month for three risk profiles
(conservative, moderate, aggressive) and is compared against simple baselines.

Data splits (fixed in `config/settings.yaml`): train 2010–2019, validation 2020–2021,
test 2022 onwards. **The test period is locked** and has not been used.

## Setup

```bash
uv sync          # install dependencies (Python 3.11)
uv run pytest    # run tests
```

## Phase 1 – Data pipeline

```bash
uv run python -m advisor.data.pipeline    # download (cached) -> clean -> features -> report
```

Downloads daily prices from Yahoo Finance (cached in `data/raw/`; delete it to force a
fresh download), builds a clean price panel and 7 monthly features per stock.
Outputs: `data/processed/` and `reports/data_summary.md`.

## Phase 2 – Backtester and baselines

```bash
uv run python -m advisor.backtest.run_baselines
```

Monthly backtester with transaction costs (0.15% per side) and interest on cash.
Baselines: EqualWeight, BuyAndHold, Momentum, InverseVolatility.
Outputs: `reports/baselines_{train,validation}.md` and equity-curve plots.

## Phase 3 – RL agent

```bash
uv run python -m advisor.rl.train         # train all profiles and seeds (~5 min on CPU)
uv run python -m advisor.rl.evaluate      # compare RL vs baselines on train + validation
uv run advise --risk moderate             # advice for the latest month (conservative|moderate|aggressive)
```

- **Environment** (`src/advisor/rl/env.py`): one step = one monthly rebalance. The agent
  sees cross-sectionally z-scored features and its current weights; it outputs scores
  that become weights via softmax (max 20% per stock, the rest in cash).
  Reward = `log(1 + net return) − λ · downside²`, with λ = 10 / 4 / 1 for
  conservative / moderate / aggressive.
- **Training** (`src/advisor/rl/train.py`): PPO, 200k timesteps, random 24-month episodes
  inside the train period. Validation Sharpe is checked every 10k steps; the best and
  final checkpoints are both saved, with early stopping. Every run is logged in
  `reports/experiments.csv`. Use `--quick` for a 10k-step smoke test (saved to `models/quick/`).
- **Evaluation** (`src/advisor/rl/evaluate.py`): mean ± std across seeds, every seed
  individually, and a paired bootstrap test of RL vs EqualWeight Sharpe.
  Output: `reports/rl_results.md` and three plots.
- **CLI** (`src/advisor/cli.py`): suggested holdings with a plain-English reason, an
  expected return from a Ridge model fitted on train only, and a review price.
  Trained models live in `models/` (not committed; run training first).

### Phase 3 results in brief (validation, 2020–2021)

| | Sharpe |
|---|---|
| EqualWeight | 1.13 |
| RL conservative (3 seeds, final ckpt) | 1.34 ± 0.14 |
| RL moderate (5 seeds, final ckpt) | 1.29 ± 0.11 |
| RL aggressive (3 seeds, final ckpt) | 1.29 ± 0.06 |

- The edge over EqualWeight is **not statistically significant** (bootstrap p ≈ 0.3, 24 months).
- **Strong overfitting:** train Sharpe ≈ 3.5–4 vs ≈ 1.3 on validation.
- The three risk profiles behave very similarly, and turnover is high (≈ 45–60% a month).

See `reports/rl_results.md` for the full tables.

## Known limitations

- Survivorship bias: today's Nifty 50 list is applied to the whole history.
- ^NSEI is a price index (no dividends), so EqualWeight is the fair benchmark.
- Only 24 validation months: low statistical power.

*Student project prototype. Not investment advice.*
