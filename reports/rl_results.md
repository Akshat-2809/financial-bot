# RL agent results (train + validation; test period LOCKED)

## Read this first: selection bias

- The **best checkpoint** of each run is chosen by its *validation* Sharpe (early stopping), so its validation results are **optimistic**: validation is no longer unseen data for it.
- The **final checkpoint** (the state when training ended) involves no checkpoint selection. Note that *when* training ended still depends on validation via early stopping, so it is less biased, not unbiased.
- The median seed for the bootstrap is also picked using validation Sharpe.
- **Only the locked test period (2022 onwards) can give an unbiased estimate.**

## Train: mean ± std across seeds

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Avg monthly turnover | Total costs | % positive months |
|---|---|---|---|---|---|---|---|---|---|
| EqualWeight | 18.8% | 15.1% | 0.80 | 1.41 | -14.9% | 1.26 | 5.4% | 1.1% | 66.4% |
| BuyAndHold | 25.6% | 16.6% | 1.09 | 1.92 | -14.7% | 1.75 | 0.0% | 0.1% | 70.6% |
| Momentum | 23.4% | 16.3% | 0.99 | 1.73 | -17.6% | 1.33 | 47.6% | 8.6% | 66.4% |
| InverseVolatility | 18.2% | 14.5% | 0.80 | 1.39 | -14.1% | 1.29 | 10.4% | 2.0% | 65.5% |
| RL conservative – best ckpt (selected on validation), 3 seed(s) | 92.7% ± 16.2% | 16.0% ± 1.1% | 3.87 ± 0.36 | 27.92 ± 7.47 | -5.8% ± 1.0% | 16.29 ± 4.58 | 78.4% ± 11.0% | 14.0% ± 1.9% | 92.7% ± 3.4% |
| RL conservative – final ckpt (no selection), 3 seed(s) | 101.9% ± 1.1% | 16.3% ± 0.6% | 4.13 ± 0.17 | 35.80 ± 7.35 | -5.1% ± 1.6% | 21.38 ± 6.41 | 84.5% ± 0.4% | 15.1% ± 0.1% | 94.4% ± 1.3% |
| RL moderate – best ckpt (selected on validation), 5 seed(s) | 70.2% ± 35.4% | 15.7% ± 1.2% | 2.95 ± 1.29 | 17.46 ± 13.36 | -7.8% ± 2.8% | 11.27 ± 8.10 | 59.6% ± 29.2% | 10.7% ± 5.2% | 84.5% ± 10.2% |
| RL moderate – final ckpt (no selection), 5 seed(s) | 84.7% ± 27.6% | 16.3% ± 0.9% | 3.48 ± 0.90 | 25.22 ± 16.15 | -6.8% ± 3.0% | 16.32 ± 11.13 | 71.9% ± 19.5% | 12.9% ± 3.5% | 87.7% ± 6.9% |
| RL aggressive – best ckpt (selected on validation), 3 seed(s) | 93.8% ± 16.5% | 17.2% ± 0.9% | 3.65 ± 0.36 | 21.51 ± 4.96 | -7.5% ± 1.4% | 12.95 ± 4.15 | 79.2% ± 9.3% | 14.2% ± 1.6% | 89.1% ± 3.9% |
| RL aggressive – final ckpt (no selection), 3 seed(s) | 102.5% ± 3.8% | 17.2% ± 0.9% | 3.95 ± 0.16 | 26.58 ± 3.94 | -6.8% ± 1.7% | 15.73 ± 3.57 | 83.9% ± 1.8% | 15.0% ± 0.3% | 92.2% ± 2.1% |

## Validation: mean ± std across seeds

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Avg monthly turnover | Total costs | % positive months |
|---|---|---|---|---|---|---|---|---|---|
| EqualWeight | 36.9% | 25.6% | 1.13 | 1.68 | -27.3% | 1.35 | 6.9% | 0.4% | 66.7% |
| BuyAndHold | 34.0% | 24.5% | 1.08 | 1.54 | -27.3% | 1.25 | 0.0% | 0.1% | 75.0% |
| Momentum | 28.0% | 25.2% | 0.87 | 1.17 | -25.9% | 1.08 | 49.0% | 1.8% | 70.8% |
| InverseVolatility | 36.5% | 24.8% | 1.14 | 1.70 | -26.7% | 1.37 | 11.9% | 0.6% | 70.8% |
| RL conservative – best ckpt (selected on validation), 3 seed(s) | 48.7% ± 6.2% | 27.6% ± 2.4% | 1.37 ± 0.11 | 2.39 ± 0.41 | -25.2% ± 1.8% | 1.94 ± 0.30 | 56.6% ± 8.8% | 2.1% ± 0.3% | 72.2% ± 2.4% |
| RL conservative – final ckpt (no selection), 3 seed(s) | 48.6% ± 6.3% | 28.1% ± 1.5% | 1.34 ± 0.14 | 2.36 ± 0.46 | -25.7% ± 1.7% | 1.90 ± 0.35 | 61.0% ± 2.7% | 2.2% ± 0.1% | 72.2% ± 2.4% |
| RL moderate – best ckpt (selected on validation), 5 seed(s) | 45.0% ± 5.6% | 26.6% ± 2.2% | 1.31 ± 0.11 | 2.16 ± 0.28 | -25.4% ± 2.0% | 1.78 ± 0.25 | 43.9% ± 18.8% | 1.7% ± 0.6% | 70.8% ± 2.9% |
| RL moderate – final ckpt (no selection), 5 seed(s) | 45.0% ± 4.6% | 27.3% ± 2.3% | 1.29 ± 0.11 | 2.18 ± 0.28 | -25.9% ± 3.1% | 1.77 ± 0.29 | 51.9% ± 13.5% | 1.9% ± 0.5% | 70.0% ± 3.5% |
| RL aggressive – best ckpt (selected on validation), 3 seed(s) | 47.5% ± 2.5% | 28.7% ± 0.3% | 1.30 ± 0.06 | 2.23 ± 0.09 | -25.4% ± 1.8% | 1.87 ± 0.12 | 56.8% ± 11.0% | 2.1% ± 0.4% | 69.4% ± 2.4% |
| RL aggressive – final ckpt (no selection), 3 seed(s) | 47.2% ± 2.9% | 28.8% ± 0.6% | 1.29 ± 0.06 | 2.18 ± 0.13 | -25.7% ± 2.5% | 1.84 ± 0.16 | 60.7% ± 4.5% | 2.2% ± 0.2% | 70.8% ± 4.2% |

## Validation: every seed individually

| Run | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Avg monthly turnover | Total costs | % positive months |
|---|---|---|---|---|---|---|---|---|---|
| conservative seed 0 – best | 49.8% | 29.8% | 1.31 | 2.28 | -27.2% | 1.83 | 64.0% | 2.4% | 70.8% |
| conservative seed 0 – final | 49.8% | 29.8% | 1.31 | 2.28 | -27.2% | 1.83 | 64.0% | 2.4% | 70.8% |
| conservative seed 1 – best | 42.0% | 25.1% | 1.29 | 2.06 | -24.5% | 1.72 | 46.8% | 1.8% | 70.8% |
| conservative seed 1 – final | 41.7% | 26.8% | 1.22 | 1.94 | -26.1% | 1.60 | 60.1% | 2.2% | 70.8% |
| conservative seed 2 – best | 54.3% | 27.9% | 1.49 | 2.84 | -23.8% | 2.28 | 58.9% | 2.2% | 75.0% |
| conservative seed 2 – final | 54.3% | 27.9% | 1.49 | 2.84 | -23.8% | 2.28 | 58.9% | 2.2% | 75.0% |
| moderate seed 0 – best | 48.7% | 29.2% | 1.31 | 2.25 | -25.6% | 1.91 | 60.3% | 2.2% | 70.8% |
| moderate seed 0 – final | 48.3% | 29.2% | 1.29 | 2.23 | -25.7% | 1.87 | 61.2% | 2.3% | 70.8% |
| moderate seed 1 – best | 45.8% | 24.4% | 1.43 | 2.45 | -22.5% | 2.04 | 54.0% | 2.0% | 70.8% |
| moderate seed 1 – final | 43.8% | 23.6% | 1.41 | 2.49 | -20.8% | 2.11 | 64.9% | 2.4% | 70.8% |
| moderate seed 2 – best | 51.8% | 28.7% | 1.40 | 2.35 | -27.3% | 1.90 | 58.1% | 2.1% | 75.0% |
| moderate seed 2 – final | 50.9% | 29.0% | 1.37 | 2.32 | -27.3% | 1.87 | 58.7% | 2.2% | 75.0% |
| moderate seed 3 – best | 40.5% | 24.8% | 1.26 | 1.99 | -24.7% | 1.64 | 26.1% | 1.0% | 70.8% |
| moderate seed 3 – final | 43.3% | 27.2% | 1.24 | 2.10 | -26.3% | 1.65 | 39.4% | 1.5% | 66.7% |
| moderate seed 4 – best | 38.3% | 26.0% | 1.15 | 1.76 | -27.2% | 1.41 | 21.0% | 0.9% | 66.7% |
| moderate seed 4 – final | 39.0% | 27.5% | 1.12 | 1.75 | -29.3% | 1.33 | 35.6% | 1.4% | 66.7% |
| aggressive seed 0 – best | 50.2% | 28.8% | 1.36 | 2.32 | -25.6% | 1.96 | 63.0% | 2.3% | 70.8% |
| aggressive seed 0 – final | 50.2% | 28.8% | 1.36 | 2.32 | -25.6% | 1.96 | 63.0% | 2.3% | 70.8% |
| aggressive seed 1 – best | 45.2% | 28.3% | 1.25 | 2.21 | -23.5% | 1.92 | 63.2% | 2.3% | 66.7% |
| aggressive seed 1 – final | 44.4% | 28.2% | 1.24 | 2.16 | -23.3% | 1.90 | 63.7% | 2.3% | 66.7% |
| aggressive seed 2 – best | 47.1% | 28.9% | 1.28 | 2.16 | -27.1% | 1.74 | 44.1% | 1.7% | 70.8% |
| aggressive seed 2 – final | 47.0% | 29.3% | 1.26 | 2.07 | -28.3% | 1.66 | 55.5% | 2.0% | 75.0% |

## Bootstrap test: Sharpe(RL moderate, median seed) − Sharpe(EqualWeight), validation

Paired bootstrap: 10,000 resamples of the 24 validation months (with replacement, same months for both strategies). p-value = share of resamples where RL's Sharpe is not higher.

| RL run | Sharpe diff (RL − EW) | 95% CI | p-value (one-sided) | Months |
|---|---|---|---|---|
| moderate seed 0 – best ckpt (selected on validation) | +0.18 | [-0.60, +0.49] | 0.279 | 24 |
| moderate seed 0 – final ckpt (no selection) | +0.17 | [-0.62, +0.48] | 0.297 | 24 |

**Low statistical power:** with only 24 monthly returns, even a large Sharpe difference is hard to distinguish from luck; a non-significant result does not show the strategies are equal. Resampling single months also ignores any autocorrelation. The best-checkpoint p-value is additionally biased in RL's favour (selection on validation).

## Expected-return model (Ridge, used only for CLI 'expected move' text)

Fitted on train rows only (119 month-ends). Rank IC = average monthly Spearman correlation between predicted and realised next-month returns.

| Period | Rank IC |
|---|---|
| train (in-sample) | 0.087 |
| validation | 0.054 |

## Plots

![Validation equity curves](rl_equity_validation.png)

![Average weights, moderate](rl_weights_moderate.png)

![Monthly turnover](rl_turnover_validation.png)

## Notes

- All RL runs use the unchanged Phase 2 backtester (same costs, cash rate, period rule).
- Training data: random 24-month episodes inside the train period only.
- Hyperparameters and every run (including smoke tests) are logged in `reports/experiments.csv`.
