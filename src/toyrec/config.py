"""Paths and YAML configuration. Everything tunable lives in configs/*.yaml."""
from __future__ import annotations

import os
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


REQUEST_FILES = {"dev": "parent_requests.jsonl", "test": "test_requests.jsonl", "lamaa": "lamaa_requests.jsonl"}


def requests_path(split: str | None = None) -> Path:
    """The request file of an evaluation split. 'dev' (default): the 90 development requests used in every round;
    'test': the held-out test requests, frozen before any system was run on them; 'lamaa': requests in Sinhala,
    Singlish and Sri Lankan English in the style of Lamaa World's customers. Scripts take --split, which sets
    TOYREC_SPLIT for everything they call."""
    split = split or os.environ.get("TOYREC_SPLIT", "dev")
    if split not in REQUEST_FILES:
        raise ValueError(f"unknown split {split!r} (use one of {sorted(REQUEST_FILES)})")
    return EVAL / "queries" / REQUEST_FILES[split]


def use_split(split: str | None) -> None:
    if split:
        requests_path(split)                       # validates the name
        os.environ["TOYREC_SPLIT"] = split
