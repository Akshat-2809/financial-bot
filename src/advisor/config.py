"""Load the YAML config files. Every other module gets its settings from here."""

from pathlib import Path

import yaml

# src/advisor/config.py -> parents[2] is the project root folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_settings() -> dict:
    """Read config/settings.yaml into a dict."""
    with open(PROJECT_ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def load_universe(settings: dict | None = None) -> list[dict]:
    """Return the list of stocks (dicts with ticker, name, sector, ...)."""
    settings = settings or load_settings()
    with open(PROJECT_ROOT / settings["paths"]["universe"]) as f:
        return yaml.safe_load(f)["stocks"]


def project_path(relative: str) -> Path:
    """Turn a path from settings.yaml into an absolute path."""
    return PROJECT_ROOT / relative
