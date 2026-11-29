import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("jas", Path(__file__).parents[1] / "scripts/evaluation/judge_audit_stats.py")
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


def test_recall_variants_and_age_tolerance():
    q = {f"r{i}": 1 for i in range(20)}                     # 20 judged relevant
    ranked = [f"r{i}" for i in range(10)]
    assert metrics.recall_at_k(ranked, q) == 0.5           # standard pooled recall
    assert metrics.rcap_at_k(ranked, q) == 1.0             # capped recall (= P@10 here)
    assert metrics.form_scores({"child_age_years": 0.17}, {"child_age_years": 0.25, "budget_max_lkr": None,
                                "interests": [], "product_type": None, "avoid": []})["age"] == 0.0   # 2 months != newborn
    assert metrics.form_scores({"child_age_years": 1.5}, {"child_age_years": 1.5, "budget_max_lkr": None,
                                "interests": [], "product_type": None, "avoid": []})["age"] == 1.0


def test_cluster_bootstrap_is_wider_for_correlated_rows():
    from toyrec.eval.stats import bootstrap_ci, bootstrap_ci_clustered
    x = [0, 0, 0, 1, 1, 1] * 10                             # each query's 3 rows are identical (fully correlated)
    g = [i // 3 for i in range(60)]
    m1, lo1, hi1 = bootstrap_ci(x)
    m2, lo2, hi2 = bootstrap_ci_clustered(x, g)
    assert m1 == m2 and (hi2 - lo2) > (hi1 - lo1)


def test_mcnemar_exact():
    from toyrec.eval.stats import mcnemar
    r = mcnemar([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert r["a_only"] == 8 and r["b_only"] == 0 and r["p"] < 0.01
    assert mcnemar([1, 0], [1, 0])["p"] == 1.0
