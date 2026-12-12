"""Bookkeeping for trained models: models/{profile}_runs.json lists every seed's
checkpoint files and validation Sharpe ratios."""

import json
from pathlib import Path

from stable_baselines3 import PPO

from advisor.strategies.rl_strategy import RLStrategy


def runs_file(models_dir: Path, profile: str) -> Path:
    return Path(models_dir) / f"{profile}_runs.json"


def save_run_record(models_dir: Path, profile: str, record: dict) -> None:
    """Add or replace the record for record['seed']."""
    path = runs_file(models_dir, profile)
    runs = load_runs(models_dir, profile) if path.exists() else []
    runs = [r for r in runs if r["seed"] != record["seed"]] + [record]
    runs.sort(key=lambda r: r["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runs, indent=2))


def load_runs(models_dir: Path, profile: str) -> list[dict]:
    path = runs_file(models_dir, profile)
    if not path.exists():
        raise FileNotFoundError(f"no trained models for '{profile}' in {models_dir} "
                                "(run: uv run python -m advisor.rl.train)")
    return json.loads(path.read_text())


def median_run(runs: list[dict], key: str = "best_val_sharpe") -> dict:
    """The run with the median value of `key` (lower middle if the count is even)."""
    ordered = sorted(runs, key=lambda r: r[key])
    return ordered[(len(ordered) - 1) // 2]


def load_strategy(record: dict, models_dir: Path, settings: dict,
                  checkpoint: str = "best") -> RLStrategy:
    """Load a saved checkpoint ('best' or 'final') as an RLStrategy."""
    model = PPO.load(Path(models_dir) / record[f"{checkpoint}_file"], device="cpu")
    return RLStrategy(model, record["tickers"],
                      settings["rl"]["max_stock_weight"], settings["rl"]["action_bound"],
                      name=f"RL {record['profile']} seed{record['seed']} ({checkpoint})")
