"""Regression tests for the code-review fixes owned by the pipeline / evaluation harness."""
import json

import numpy as np
import pytest

from toyrec.config import DATA
from toyrec.extract.schema import PreferenceForm

needs_data = pytest.mark.skipif(not (DATA / "products.parquet").exists(), reason="needs processed data")


def test_guard_ranges_replaces_impossible_ages_with_rule_reading():
    from toyrec.pipeline import guard_ranges
    form, info = guard_ranges("a present for my 40 year old husband", PreferenceForm(child_age_years=40), {})
    assert form.child_age_years is None and info["guarded"] == ["child_age_years"]
    form, _ = guard_ranges("1000 piece puzzle for a newborn", PreferenceForm(child_age_years=1000), {})
    assert form.child_age_years == 0.25                       # the rule reader keeps the safety-relevant age
    form, info = guard_ranges("toy for 5 year old", PreferenceForm(child_age_years=5), {})
    assert form.child_age_years == 5 and "guarded" not in info


@needs_data
def test_degenerate_age_range_means_and_up():
    from toyrec.catalog import products
    p = products()
    assert not (p["age_max_years"] <= p["age_min_years"]).any()


@needs_data
def test_preschool_products_get_leaf_types():
    from toyrec.catalog import products
    p = products()
    cars = p[(p.subcategory == "Preschool") & (p.leaf_category == "Cars, Trucks, Boats & Planes")]
    assert len(cars) and all("vehicles" in s and "baby_toddler" not in s for s in cars.ptypes)


@needs_data
def test_interest_match_uses_whole_stemmed_words():
    from toyrec.catalog import products
    from toyrec.recommend.scorer import interest_match
    p = products()
    titles = p["title"].str.lower()
    card_only = np.flatnonzero((titles.str.contains(r"\bcards?\b") & ~titles.str.contains(r"\bcars?\b")).to_numpy())[:50]
    assert interest_match(card_only, ["cars"]).sum() == 0     # 'cars' no longer matches 'cards'


@needs_data
def test_relaxed_items_never_outrank_compliant_ones():
    from toyrec.catalog import products
    from toyrec.pipeline import System, recommend
    from toyrec.retrieval import filters
    sysd = System("t", extractor="rules", retriever="bm25", query_from_form=True, use_avoid=True, scorer=True, relax=True)
    text = "musical toy for a 1 year old under Rs 300, nothing too loud"
    res = recommend(text, sysd)
    p = products().set_index("parent_asin", drop=False)
    ok = filters.mask(p.loc[res.ranked], res.form, use_avoid=True)
    # once a non-compliant (relaxed) item appears, no compliant item may follow it
    first_bad = int(np.argmin(ok)) if not ok.all() else len(ok)
    assert ok[:first_bad].all() and not ok[first_bad:].any()


def test_judgments_are_tied_to_request_text(tmp_path, monkeypatch):
    from toyrec.eval import judge
    path = tmp_path / "j.jsonl"
    reqs = [{"id": "q1", "text": "new wording"}]
    path.write_text(json.dumps({"qid": "q1", "asin": "A", "grade": 2, "text_sha": judge.text_sha("old wording")}) + "\n"
                    + json.dumps({"qid": "q1", "asin": "B", "grade": 1, "text_sha": judge.text_sha("new wording")}) + "\n")
    monkeypatch.setattr(judge, "JUDGMENTS", path)
    assert judge.load_judgments(reqs) == {"q1": {"B": 1}}
    assert judge.load_judgments() == {"q1": {"A": 2, "B": 1}}


def test_leakage_check_catches_copied_clause_not_generic_words():
    from toyrec.eval import leakage
    leakage.eval_ngrams.cache_clear()
    assert leakage.leaks("My 4 year old copies his dad fixing things all day, want a toolbox", 4)
    assert not leakage.leaks("Looking for a toy for my 5 year old son, budget Rs 3000", 4)


def test_guard_budget_and_misplaced_avoid():
    from toyrec.pipeline import guard_ranges
    form, info = guard_ranges("$15 toy for a 6 year old", PreferenceForm(child_age_years=6, budget_max_lkr=15), {})
    assert form.budget_max_lkr == 4500 and "budget_max_lkr" in info["guarded"]
    form, _ = guard_ranges("toy for a 5 year old under Rs 50", PreferenceForm(budget_max_lkr=50), {})
    assert form.budget_max_lkr == 50                          # an explicit small rupee amount is kept
    form, info = guard_ranges("no batteries, no small parts", PreferenceForm(interests=["batteries", "small_parts", "cars"]), {})
    assert form.interests == ["cars"] and form.avoid == ["batteries", "small_parts"]


def test_usd_budget_always_defers_to_rule_reading():
    from toyrec.pipeline import guard_ranges
    form, _ = guard_ranges("$150 toy for my son", PreferenceForm(budget_max_lkr=150), {})
    assert form.budget_max_lkr == 45000                                       # 150 USD x 300


def test_usd_budget_filled_when_model_reads_none():
    from toyrec.pipeline import guard_ranges
    form, _ = guard_ranges("$15 toy for a 6 year old", PreferenceForm(child_age_years=6), {})
    assert form.budget_max_lkr == 4500
