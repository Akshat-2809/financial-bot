"""Tests for the RL environment."""

import numpy as np
import pandas as pd
import pytest

from advisor.backtest.engine import monthly_rate, simulate
from advisor.features.monthly import FEATURE_COLUMNS, TARGET_COLUMN
from advisor.rl.env import make_env, reward_function
from advisor.rl.spaces import scores_to_weights
from advisor.strategies.base import Strategy, validate_weights
from tests.rl_fixtures import TICKERS, synthetic_panel, synthetic_settings

N_FEATURE_VALUES = len(TICKERS) * len(FEATURE_COLUMNS)


@pytest.fixture(scope="module")
def panel():
    return synthetic_panel()


@pytest.fixture
def settings():
    return synthetic_settings()


def test_observation_shape(panel, settings):
    env = make_env(panel, settings, "moderate")
    obs, _ = env.reset(seed=0)
    expected = len(TICKERS) * 7 + len(TICKERS) + 1   # z-scores + stock weights + cash
    assert obs.shape == (expected,)
    assert env.observation_space.shape == (expected,)
    assert env.action_space.shape == (len(TICKERS) + 1,)
    # starts in cash
    assert np.all(obs[N_FEATURE_VALUES:-1] == 0) and obs[-1] == 1


def test_observation_is_cross_sectional_zscore(panel, settings):
    env = make_env(panel, settings, "moderate")
    obs, _ = env.reset(options={"start": 3})
    z = obs[:N_FEATURE_VALUES].reshape(len(TICKERS), len(FEATURE_COLUMNS))
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-4)


def test_target_never_in_observation(panel, settings):
    """Replace fwd_return_1m with NaN or with other values: the feature part of
    every observation must not change (and contain no NaN)."""
    no_target = panel.copy()
    no_target[TARGET_COLUMN] = np.nan
    env_a = make_env(panel, settings, "moderate")
    env_b = make_env(no_target, settings, "moderate")
    obs_a, _ = env_a.reset(options={"start": 0})
    obs_b, _ = env_b.reset(options={"start": 0})
    np.testing.assert_array_equal(obs_a, obs_b)

    changed = panel.copy()
    changed[TARGET_COLUMN] = 0.3
    env_c = make_env(changed, settings, "moderate")
    env_c.reset(options={"start": 0})
    action = np.zeros(len(TICKERS) + 1)
    for _ in range(5):
        obs_a, *_ = env_a.step(action)
        obs_c, *_ = env_c.step(action)
        np.testing.assert_array_equal(obs_a[:N_FEATURE_VALUES], obs_c[:N_FEATURE_VALUES])


def test_scores_to_weights_cap_and_validity():
    scores = np.array([10.0, -10, -10, -10, -10, -10, -10])   # all-in on stock A
    w = scores_to_weights(scores, max_stock_weight=0.2, action_bound=5.0)
    assert w[0] == pytest.approx(0.2)            # capped
    assert 1 - w.sum() == pytest.approx(0.8, abs=1e-3)   # excess went to cash
    validate_weights(pd.Series(w, index=TICKERS), pd.Index(TICKERS))

    w0 = scores_to_weights(np.zeros(7), 0.2, 5.0)   # zero scores -> 1/(N+1) each
    np.testing.assert_allclose(w0, 1 / 7)


def test_random_actions_give_valid_weights(panel, settings):
    env = make_env(panel, settings, "moderate")
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = scores_to_weights(rng.normal(0, 4, len(TICKERS) + 1), 0.2, 5.0)
        validate_weights(pd.Series(w, index=TICKERS), pd.Index(TICKERS))
        assert w.max() <= 0.2 + 1e-12


def test_reward_hand_calculation():
    # gain: no penalty -> log(1.02)
    assert reward_function(0.02, 0.005, 4) == pytest.approx(np.log(1.02))
    # loss: log(0.97) - 4 * (-0.03 - 0.005)^2 = -0.030459 - 0.0049 = -0.035359
    assert reward_function(-0.03, 0.005, 4) == pytest.approx(np.log(0.97) - 4 * 0.035 ** 2)
    # positive but below rf is still penalised
    assert reward_function(0.001, 0.005, 10) == pytest.approx(np.log(1.001) - 10 * 0.004 ** 2)


def test_env_reward_uses_profile_lambda(panel, settings):
    env = make_env(panel, settings, "conservative")
    env.reset(options={"start": 0})
    _, reward, _, _, info = env.step(np.zeros(len(TICKERS) + 1))
    assert reward == pytest.approx(reward_function(info["net"], env.rf_monthly, 10))


def test_episode_length_and_truncation(panel, settings):
    env = make_env(panel, settings, "moderate")   # 23 train months, episodes of 12
    action = np.zeros(len(TICKERS) + 1)

    env.reset(options={"start": 0})
    steps = 0
    while True:
        *_, truncated, _ = env.step(action)
        steps += 1
        if truncated:
            break
    assert steps == 12

    env.reset(options={"start": env.n_months - 5})   # near the end of train
    steps = 0
    while True:
        *_, truncated, _ = env.step(action)
        steps += 1
        if truncated:
            break
    assert steps == 5   # cut at the end of the train period


def test_episodes_stay_inside_train(panel, settings):
    env = make_env(panel, settings, "moderate")
    assert env.dates.max() < pd.Timestamp(settings["splits"]["train"]["end"])
    for seed in range(20):
        env.reset(seed=seed)
        assert 0 <= env.start < env.n_months


def test_env_transition_equals_backtester(panel, settings):
    """Same weights through the env and through simulate() -> identical returns."""
    env = make_env(panel, settings, "moderate")
    env.episode_months = env.n_months
    env.reset(options={"start": 0})
    rng = np.random.default_rng(3)
    weights_used, env_net, env_turnover = [], [], []
    for _ in range(env.n_months):
        *_, info = env.step(rng.normal(0, 2, len(TICKERS) + 1))
        weights_used.append(info["weights"])
        env_net.append(info["net"])
        env_turnover.append(info["turnover"])

    class Replay(Strategy):
        def __init__(self):
            self.k = 0

        def decide(self, date, features_at_t, current_weights):
            w = pd.Series(weights_used[self.k], index=env.tickers)
            self.k += 1
            return w

    earn = env.dates + pd.offsets.MonthEnd(1)
    result = simulate(Replay(), panel, env.dates, earn, env.cost_per_side, env.rf_monthly)
    np.testing.assert_allclose(result.returns_net.to_numpy(), env_net, rtol=1e-12)
    np.testing.assert_allclose(result.turnover.to_numpy(), env_turnover, rtol=1e-12)


def test_env_refuses_test_period(panel, settings):
    with pytest.raises(PermissionError):
        make_env(panel, settings, "moderate", period="test")


def test_rf_monthly_matches_settings(panel, settings):
    assert make_env(panel, settings, "moderate").rf_monthly == pytest.approx(monthly_rate(0.065))
