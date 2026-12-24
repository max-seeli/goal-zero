"""Checkout settings and storage paths shared by the experiment commands."""

import os
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]


def local_setting(name: str, default: str = "") -> str:
    if name in os.environ:
        return os.environ[name]
    return dotenv_values(REPO_ROOT / ".env", interpolate=False).get(name) or default


def storage_root() -> Path:
    return (REPO_ROOT / Path(local_setting("GOAL_ZERO_ROOT", ".")).expanduser()).resolve()


def data_root() -> Path:
    return storage_root() / "data"


def results_root() -> Path:
    return storage_root() / "results"


def plots_root() -> Path:
    return results_root() / "plots"
