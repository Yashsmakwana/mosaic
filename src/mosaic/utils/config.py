"""Configuration loader and environment manager for MOSAIC."""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from dotenv import load_dotenv

# Automatically load .env if present
load_dotenv()


def get_project_root() -> Path:
    """Finds the repository root directory (where pyproject.toml resides)."""
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def load_yaml(path: Path) -> Dict[str, Any]:
    """Loads and parses a YAML file safely."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_config(config_name: Optional[str] = None) -> Dict[str, Any]:
    """Loads all configuration files or a specific config by name.

    If config_name is None, loads and aggregates:
    - project.yaml
    - engines.yaml
    - dataset.yaml
    - meta_evaluator.yaml

    Applies environment variable overrides where applicable.
    """
    root = get_project_root()
    configs_dir = root / "configs"

    if config_name:
        target_path = configs_dir / (f"{config_name}.yaml" if not config_name.endswith(".yaml") else config_name)
        cfg = load_yaml(target_path)
    else:
        cfg = {
            "project": load_yaml(configs_dir / "project.yaml"),
            "engines": load_yaml(configs_dir / "engines.yaml"),
            "dataset": load_yaml(configs_dir / "dataset.yaml"),
            "meta_evaluator": load_yaml(configs_dir / "meta_evaluator.yaml"),
        }

    # Environment variable overrides
    if "GEMINI_API_KEY" in os.environ and "meta_evaluator" in cfg:
        cfg["meta_evaluator"]["api_key"] = os.environ["GEMINI_API_KEY"]
    if "STOCKFISH_PATH" in os.environ and "engines" in cfg:
        cfg["engines"].setdefault("analysis", {}).setdefault("stockfish", {})["binary_path"] = os.environ["STOCKFISH_PATH"]
    if "LC0_PATH" in os.environ and "engines" in cfg:
        cfg["engines"].setdefault("analysis", {}).setdefault("lc0", {})["binary_path"] = os.environ["LC0_PATH"]

    return cfg
