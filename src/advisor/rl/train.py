"""Train PPO agents for each risk profile and seed.

    uv run python -m advisor.rl.train            # full run (all profiles, all seeds)
    uv run python -m advisor.rl.train --quick    # smoke test: 10k steps, seed 0

Every 10k timesteps the agent is backtested on VALIDATION; the checkpoint with
the best validation Sharpe is kept (early stopping after `patience` evaluations
without improvement). The final checkpoint is saved too, so results can also be
reported WITHOUT validation-based selection.
Every run is appended to reports/experiments.csv.
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.backtest.engine import monthly_rate, run_backtest
from advisor.backtest.metrics import sharpe
from advisor.config import load_settings, project_path
from advisor.rl.env import make_env
from advisor.rl.runs import save_run_record
from advisor.strategies.rl_strategy import RLStrategy

logger = logging.getLogger("advisor.train")


def backtest_sharpe(model, tickers, panel, settings, period) -> float:
    rl = settings["rl"]
    strategy = RLStrategy(model, tickers, rl["max_stock_weight"], rl["action_bound"])
    result = run_backtest(strategy, panel, period, settings)
    return sharpe(result.returns_net, monthly_rate(settings["risk_free_annual"]))


class ValidationCallback(BaseCallback):
    """Every `eval_every` timesteps: validation Sharpe, keep the best, stop early."""

    def __init__(self, evaluate, eval_every: int, patience: int, best_path: Path):
        super().__init__()
        self.evaluate = evaluate
        self.eval_every = eval_every
        self.patience = patience
        self.best_path = best_path
        self.next_eval = eval_every
        self.best_sharpe = float("-inf")
        self.best_step = 0
        self.evals_without_improvement = 0
        self.history = []          # (timesteps, validation Sharpe)

    def run_evaluation(self) -> None:
        value = self.evaluate(self.model)
        self.history.append((self.num_timesteps, value))
        if value > self.best_sharpe:
            self.best_sharpe, self.best_step = value, self.num_timesteps
            self.evals_without_improvement = 0
            self.model.save(self.best_path)
        else:
            self.evals_without_improvement += 1
        logger.info("  step %7d  validation Sharpe %.3f  (best %.3f @ %d)",
                    self.num_timesteps, value, self.best_sharpe, self.best_step)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self.run_evaluation()
            if self.evals_without_improvement >= self.patience:
                logger.info("  early stop: no improvement in %d evaluations", self.patience)
                return False
        return True


def train_one(panel, settings, profile: str, seed: int, timesteps: int,
              models_dir: Path, quick: bool, experiments_csv: Path) -> dict:
    rl = settings["rl"]
    ppo = dict(rl["ppo"])
    net_arch = ppo.pop("net_arch")
    models_dir.mkdir(parents=True, exist_ok=True)
    best_file = f"{profile}_seed{seed}.zip"
    final_file = f"{profile}_seed{seed}_final.zip"

    env = DummyVecEnv([lambda: make_env(panel, settings, profile, "train")
                       for _ in range(rl["n_envs"])])
    tickers = env.envs[0].unwrapped.tickers
    model = PPO("MlpPolicy", env, policy_kwargs={"net_arch": net_arch},
                seed=seed, device="cpu", verbose=0, **ppo)

    def evaluate(m):
        return backtest_sharpe(m, tickers, panel, settings, "validation")

    callback = ValidationCallback(evaluate, rl["eval_every"], rl["patience"],
                                  models_dir / best_file)
    started = time.time()
    model.learn(total_timesteps=timesteps, callback=callback)
    if not callback.history or callback.history[-1][0] != model.num_timesteps:
        callback.run_evaluation()   # make sure the last state was evaluated too
    model.save(models_dir / final_file)
    minutes = (time.time() - started) / 60

    best_model = PPO.load(models_dir / best_file, device="cpu")
    record = {
        "profile": profile, "seed": seed, "tickers": tickers,
        "best_file": best_file, "final_file": final_file,
        "best_step": callback.best_step, "timesteps_trained": int(model.num_timesteps),
        "best_val_sharpe": callback.best_sharpe,
        "final_val_sharpe": callback.history[-1][1],
        "train_sharpe_best": backtest_sharpe(best_model, tickers, panel, settings, "train"),
        "train_sharpe_final": backtest_sharpe(model, tickers, panel, settings, "train"),
    }
    save_run_record(models_dir, profile, record)

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "quick": quick, "profile": profile, "seed": seed,
        "timesteps_planned": timesteps, "timesteps_trained": record["timesteps_trained"],
        "best_step": record["best_step"], "n_evaluations": len(callback.history),
        "minutes": round(minutes, 2),
        "risk_lambda": settings["risk_profiles"][profile],
        "episode_months": rl["episode_months"], "max_stock_weight": rl["max_stock_weight"],
        "action_bound": rl["action_bound"], "n_envs": rl["n_envs"],
        "eval_every": rl["eval_every"], "patience": rl["patience"],
        "net_arch": str(net_arch), **ppo,
        "cost_per_side": settings["cost_per_side"],
        "best_val_sharpe": round(record["best_val_sharpe"], 4),
        "final_val_sharpe": round(record["final_val_sharpe"], 4),
        "train_sharpe_best": round(record["train_sharpe_best"], 4),
        "train_sharpe_final": round(record["train_sharpe_final"], 4),
    }
    pd.DataFrame([row]).to_csv(experiments_csv, mode="a", index=False,
                               header=not experiments_csv.exists())
    logger.info("%s seed %d done in %.0f s: best val Sharpe %.3f @ %d, final %.3f, "
                "train Sharpe (best) %.3f", profile, seed, minutes * 60, record["best_val_sharpe"],
                record["best_step"], record["final_val_sharpe"], record["train_sharpe_best"])
    return record


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train PPO portfolio agents.")
    parser.add_argument("--quick", action="store_true", help="smoke test: 10k steps, seed 0")
    parser.add_argument("--profiles", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    args = parser.parse_args(argv)

    settings = load_settings()
    rl = settings["rl"]
    panel = pd.read_parquet(project_path(settings["paths"]["processed_dir"]) / "features_monthly.parquet")
    models_dir = project_path(settings["models_dir"])
    if args.quick:
        models_dir = models_dir / "quick"
    experiments_csv = project_path(settings["paths"]["reports_dir"]) / "experiments.csv"

    profiles = args.profiles or list(settings["risk_profiles"])
    timesteps = args.timesteps or (rl["quick"]["total_timesteps"] if args.quick else rl["total_timesteps"])
    for profile in profiles:
        seeds = args.seeds or (rl["quick"]["seeds"] if args.quick else rl["seeds"][profile])
        for seed in seeds:
            logger.info("Training %s seed %d for %d timesteps", profile, seed, timesteps)
            train_one(panel, settings, profile, seed, timesteps, models_dir,
                      args.quick, experiments_csv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
