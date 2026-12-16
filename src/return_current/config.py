from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tomllib


CONFIG_DIR = Path(__file__).resolve().with_name("configs")


@lru_cache(maxsize=None)
def load_config(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.toml"
    with path.open("rb") as fh:
        return tomllib.load(fh)


def physics_config() -> dict:
    return load_config("physics")


def cases_config() -> dict:
    return load_config("cases")


def plotting_config() -> dict:
    return load_config("plotting")


def style_config() -> dict:
    return load_config("style")
