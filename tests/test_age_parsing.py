import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
spec = importlib.util.spec_from_file_location("bp", Path(__file__).parents[1] / "scripts/data/02_build_products.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


@pytest.mark.parametrize("raw,expected", [
    ("4 - 8 years", (4.0, 8.0)),          # unit only after the second number (the original bug)
    ("6 - 10 years", (6.0, 10.0)),
    ("36 months - 12 years", (3.0, 12.0)),
    ("18 months - 3 years", (1.5, 3.0)),
    ("8 years and up", (8.0, None)),
    ("12 months and up", (1.0, None)),
    ("204 years and up", (None, None)),
    ("", (None, None)),
    (None, (None, None)),
])
def test_parse_age(raw, expected):
    assert bp.parse_age(raw) == expected
