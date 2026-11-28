import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("jas", Path(__file__).parents[1] / "scripts/judge_audit_stats.py")
jas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jas)


def test_weighted_kappa_perfect_and_chance():
    assert jas.weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert jas.weighted_kappa([0, 2, 0, 2], [2, 0, 2, 0]) < 0          # systematic disagreement


def test_consensus_rules():
    assert jas.consensus(2, 2, None) == 2
    assert jas.consensus(1, 2, 2) == 2
    assert jas.consensus(0, 2, 1) == 1                                   # median when all differ
