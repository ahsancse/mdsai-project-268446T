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

from toyrec.eval import metrics  # noqa: E402


def test_interests_f1_normalisation():
    m = metrics.topics_match
    assert m("ride on", "ride-on") and m("jigsaw puzzle", "puzzles") and m("dinos", "dinosaurs")
    assert m("aeroplane", "aeroplanes") and m("train set", "trains") and m("shape sorter", "shapes")
    assert not m("art", "party bags")            # v1 bug: substring of the whole string
    assert not m("board games", "card games")    # only the generic word 'games' is shared
    assert metrics.interests_f1(["cars", "learning"], ["cars", "learning"]) == 1.0
    assert metrics.interests_f1([], []) == 1.0 and metrics.interests_f1(["x"], []) == 0.0


def test_ndcg_and_recall_basics():
    q = {"a": 2, "b": 1, "c": 0}
    assert metrics.ndcg_at_k(["a", "b", "c"], q) == 1.0
    assert metrics.ndcg_at_k(["c", "b", "a"], q) < 1.0
    assert metrics.recall_at_k(["a", "x"], q, k=2) == 0.5
