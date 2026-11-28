"""Paths and YAML configuration. Everything tunable lives in configs/*.yaml."""
from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
INDEXES = ROOT / "data" / "indexes"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
EVAL = ROOT / "eval"


@cache
def load(name: str) -> dict:
    """Load configs/<name>.yaml (cached)."""
    with open(ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)
