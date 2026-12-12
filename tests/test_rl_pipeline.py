"""RLStrategy, training loop, Ridge model, bootstrap and CLI (tiny synthetic runs)."""

import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import PPO

from advisor import cli
from advisor.backtest.engine import run_backtest
from advisor.backtest.metrics import bootstrap_sharpe_difference
from advisor.features.monthly import TARGET_COLUMN
from advisor.models.expected_return import fit_on_train, period_decision_dates
from advisor.rl import train
from advisor.rl.env import make_env
from advisor.rl.runs import load_runs, median_run, save_run_record
from advisor.strategies.base import validate_weights
from advisor.strategies.rl_strategy import RLStrategy
from tests.rl_fixtures import TICKERS, synthetic_panel, synthetic_prices, synthetic_settings


@pytest.fixture(scope="module")
def panel():
    return synthetic_panel()


@pytest.fixture(scope="module")
def tiny_model(panel):
    settings = synthetic_settings()
    env = make_env(panel, settings, "moderate")
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=1,
                policy_kwargs={"net_arch": [16, 16]}, seed=0, device="cpu")
    model.learn(128)
    return model


def test_rl_strategy_through_backtester(panel, tiny_model):
    settings = synthetic_settings()
    strategy = RLStrategy(tiny_model, TICKERS)
    for period in ("train", "validation"):
        result = run_backtest(strategy, panel, period, settings)
        for _, w in result.weights.iterrows():
            validate_weights(w, pd.Index(TICKERS))
            assert w.max() <= 0.2 + 1e-12
        assert result.returns_net.notna().all()


def test_train_one_logs_and_saves(panel, tmp_path):
    settings = synthetic_settings()
    csv = tmp_path / "experiments.csv"
    record = train.train_one(panel, settings, "moderate", 0, 256, tmp_path / "models",
                             quick=True, experiments_csv=csv)
    assert (tmp_path / "models" / "moderate_seed0.zip").exists()
    assert (tmp_path / "models" / "moderate_seed0_final.zip").exists()
    log = pd.read_csv(csv)
    assert len(log) == 1
    for column in ("timestamp", "profile", "seed", "learning_rate", "net_arch",
                   "best_val_sharpe", "final_val_sharpe", "train_sharpe_best"):
        assert column in log.columns
    assert load_runs(tmp_path / "models", "moderate")[0]["seed"] == 0
    assert np.isfinite(record["best_val_sharpe"])

    train.train_one(panel, settings, "moderate", 1, 256, tmp_path / "models", True, csv)
    assert len(pd.read_csv(csv)) == 2   # every run is appended


def test_median_run():
    runs = [{"seed": s, "best_val_sharpe": v} for s, v in [(0, 0.5), (1, 0.9), (2, 0.1)]]
    assert median_run(runs)["seed"] == 0
    assert median_run(runs[:2])["seed"] == 0   # even count: lower middle


# ---------- expected-return model ----------

def test_ridge_fitted_on_train_rows_only(panel):
    settings = synthetic_settings()
    model = fit_on_train(panel, settings)
    train_end = pd.Timestamp(settings["splits"]["train"]["end"])
    val_start = pd.Timestamp(settings["splits"]["validation"]["start"])
    assert model.fitted_dates.max() < train_end         # last train decision (earns by train end)
    assert (model.fitted_dates < val_start).all()
    train_decisions = period_decision_dates(panel, settings, "train")
    assert model.fitted_dates.equals(pd.DatetimeIndex(train_decisions))


def test_ridge_ignores_later_targets(panel):
    """Changing validation/test targets must not change the fitted model."""
    settings = synthetic_settings()
    changed = panel.copy()
    later = changed.index.get_level_values("date") >= pd.Timestamp("2011-12-01")
    changed.loc[later, TARGET_COLUMN] = 5.0
    a = fit_on_train(panel, settings).ridge.coef_
    b = fit_on_train(changed, settings).ridge.coef_
    np.testing.assert_array_equal(a, b)


def test_rank_ic_is_a_correlation(panel):
    settings = synthetic_settings()
    model = fit_on_train(panel, settings)
    ic = model.rank_ic(panel, period_decision_dates(panel, settings, "validation"))
    assert -1 <= ic <= 1


# ---------- bootstrap ----------

def test_bootstrap_identical_series():
    r = pd.Series(np.random.default_rng(0).normal(0.01, 0.05, 24))
    b = bootstrap_sharpe_difference(r, r, 0.005, n_resamples=500)
    assert b["observed"] == pytest.approx(0)
    assert b["p_value"] == 1.0          # never strictly better


def test_bootstrap_clearly_better_series():
    r = pd.Series(np.random.default_rng(0).normal(0.01, 0.05, 24))
    b = bootstrap_sharpe_difference(r + 0.03, r, 0.005, n_resamples=500)
    assert b["observed"] > 0 and b["p_value"] < 0.01
    assert b["ci_low"] > 0


# ---------- CLI ----------

def test_cli_end_to_end(panel, tiny_model, tmp_path, capsys):
    processed = tmp_path / "processed"
    processed.mkdir()
    panel.to_parquet(processed / "features_monthly.parquet")
    synthetic_prices().to_parquet(processed / "prices_daily.parquet")

    models = tmp_path / "models"
    models.mkdir()
    tiny_model.save(models / "moderate_seed0.zip")
    save_run_record(models, "moderate", {
        "profile": "moderate", "seed": 0, "tickers": TICKERS,
        "best_file": "moderate_seed0.zip", "final_file": "moderate_seed0.zip",
        "best_val_sharpe": 0.5, "final_val_sharpe": 0.5,
    })

    cli.main(["--risk", "moderate", "--models-dir", str(models),
              "--processed-dir", str(processed)])
    out = capsys.readouterr().out
    assert "Hold " in out and "expected ~" in out and "Why: " in out and "Review if price" in out
    assert "Cash:" in out
    assert out.strip().endswith("Student project prototype. Not investment advice.")


def test_explain_picks_two_largest_z():
    z = pd.Series({"ret_1m": 0.1, "ret_3m": 0.2, "ret_6m": 2.5, "ret_12m": 0.0,
                   "vol_3m": -1.8, "rsi_14": 0.3, "dist_ma200": -0.4})
    assert cli.explain(z) == "strong 6-month momentum, below-average volatility"


def test_review_price():
    # vol 34.64% a year -> 10% a month -> 2 x 10% below 1000 = 800
    assert cli.review_price(1000, 0.1 * np.sqrt(12)) == pytest.approx(800)
