import pytest

from toyrec.config import load as real_load
from toyrec.explain import writer
from toyrec.explain.writer import check
from toyrec.extract.schema import PreferenceForm

F = {"title": "Race Track Set", "category": "Vehicles", "age": "3-8 years", "price": "Rs 4,500", "rating": "4.6/5 from 1,200 ratings"}
Q = [{"id": "R1", "text": "My 4 year old plays with it every day."}]

# Code review C27: an evidence block with labels [R1]-[R3] and the scale '4.4/5' used to allow 1, 2, 3 and 5 anywhere.
KIT = {"title": "Science Experiment Kit", "category": "STEM", "age": "8-14 years", "price": "Rs 6,600",
       "rating": "4.4/5 from 1,234 ratings"}
KQ = [{"id": "R1", "text": "My son loves the experiments."}, {"id": "R2", "text": "Great value for the money."},
      {"id": "R3", "text": "The instructions are clear and easy to follow."}]
CITED = " and one parent says their son loves the experiments [R1]."
FORM = PreferenceForm(child_age_years=9, budget_max_lkr=7000)


def test_grounded_text_passes():
    assert check("This race track suits a 4 year old and costs Rs 4,500. A parent says their child plays daily [R1].", F, Q) == []


def test_invented_number_and_missing_citation_fail():
    problems = check("Great for ages 10 and up, only Rs 2,000 and very durable for every child.", F, Q)
    assert any("10" in p for p in problems) and any("2,000" in p for p in problems)
    assert "no review citation" in problems


def test_unknown_citation_fails():
    assert "unknown citation R3" in check("Kids love it according to one parent review here [R3].", F, Q)


def test_numbers_from_the_request_are_allowed_only_through_the_form():
    text = "Good for your 7 year old: rated 4.6/5 and a parent says their child plays daily [R1]."
    assert check(text, F, Q, request="dinosaur toys for my 7yo son", form=PreferenceForm(child_age_years=7)) == []
    assert any("7" in p for p in check(text, F, Q, request=""))      # 7 is neither in the evidence nor the form
    # C27: a number found only in the request text is no longer allowed anywhere
    assert "number not in evidence: 7" in check(text, F, Q, request="dinosaur toys for my 7yo son")


def test_other_request_numbers_are_not_allowed():
    problems = check("Your 3 kids can share it" + CITED, KIT, KQ, request="a kit my 3 kids can share, under 7k", form=FORM)
    assert "number not in evidence: 3" in problems


def test_form_numbers_need_allow_request_numbers(monkeypatch):
    cfg = real_load("explain")
    off = {**cfg, "claim_check": {**cfg["claim_check"], "allow_request_numbers": False}}
    monkeypatch.setattr(writer, "load", lambda name: off if name == "explain" else real_load(name))
    assert "number not in evidence: 9" in check("Your 9 year old will enjoy it" + CITED, KIT, KQ, form=FORM)


@pytest.mark.parametrize("claim", ["It is perfect for ages 3 and up", "Great for 2 year olds", "Safe from age 1",
                                   "Made for ages 5+", "Comes with 3 complete kits"])
def test_citation_labels_and_rating_scale_do_not_allow_numbers(claim):
    assert any(p.startswith("number not in evidence") for p in check(claim + CITED, KIT, KQ))


@pytest.mark.parametrize("claim", ["It is perfect for ages 3 and up", "Great for 2 year olds", "Safe from age 1",
                                   "Made for ages 5+", "Fun for kids aged 3-5", "Suitable for 16+ years"])
def test_ages_outside_the_product_range_fail(claim):
    assert any(p.startswith("age outside 8-14 years") for p in check(claim + CITED, KIT, KQ))


@pytest.mark.parametrize("claim", ["Designed for ages 8-14", "Recommended for 8-14 year olds", "A good pick for ages 8 and up"])
def test_ages_inside_the_product_range_pass(claim):
    assert check(claim + CITED, KIT, KQ) == []


def test_a_childs_age_is_not_a_claim_about_the_product():
    qs = [{"id": "R1", "text": "Even my 6 year old could follow the steps."}]
    assert check("One parent says even their 6 year old could follow the steps [R1].", KIT, qs) == []
    assert check("Your 9 year old will enjoy it" + CITED, KIT, KQ, form=FORM) == []
    assert not any(p.startswith("age outside") for p in check("It has 260+ pieces" + CITED, KIT, KQ))


def test_open_ended_product_age():
    six_plus = {**KIT, "age": "6+ years"}
    assert check("Made for kids aged 6 and up" + CITED, six_plus, KQ) == []
    assert any(p.startswith("age outside 6+ years") for p in check("Made for kids aged 3-5" + CITED, six_plus, KQ))


def test_ages_in_months_and_rounded_product_bounds():
    baby = {**KIT, "age": "0.5-2 years", "title": "Soft Stacking Cups 6-24 months"}
    assert check("Made for babies, ages 6-24 months" + CITED, baby, KQ) == []
    assert any(p.startswith("age outside") for p in check("Fine for ages 3 months and up" + CITED, baby, KQ))
    gym = {**KIT, "age": "0.666667-3 years", "title": "Baby Play Gym for 8 months and up"}   # 8/12 rounded up by :g
    assert check("A play gym for babies 8 months and up" + CITED, gym, KQ) == []
    form = PreferenceForm(child_age_years=1.5)                                                 # "my 18 month old"
    assert check("A good fit for your 18 month old" + CITED, {**baby, "title": "Soft Stacking Cups"}, KQ, form=form) == []


def test_rating_scale_and_multi_review_citations_pass():
    assert check("It is rated 4.4 out of 5 and one parent says their son loves the experiments [R1, R2].", KIT, KQ) == []
    assert check("Rated 4.4/5 by 1,234 buyers, and one parent says their son loves the experiments [R1][R3].", KIT, KQ) == []
    assert "unknown citation R4" in check("Rated 4.4/5 and one parent says their son loves the experiments [R1, R4].", KIT, KQ)


def test_budget_is_allowed_as_the_budget_but_not_as_the_price():
    assert "price not in evidence: Rs 7,000" in check("This kit costs Rs 7,000" + CITED, KIT, KQ, form=FORM)
    assert check("At Rs 6,600 it fits your budget of Rs 7,000" + CITED, KIT, KQ, form=FORM) == []
    assert check("It is under your Rs 7,000 budget" + CITED, KIT, KQ, form=FORM) == []


def test_price_claims_need_a_listed_price():
    unpriced = {**KIT, "price": None}
    form = PreferenceForm(budget_max_lkr=3500)
    for text in ["It costs about Rs 3,500, within your budget", "It costs about 3500", "It is under your Rs 3,500 budget"]:
        assert any(p.startswith("price not in evidence") for p in check(text + CITED, unpriced, KQ, form=form)), text
    assert check("It fits your budget of Rs 3,500" + CITED, unpriced, KQ, form=form) == []


def test_under_the_budget_must_be_true():
    form = PreferenceForm(budget_max_lkr=5000)
    assert any(p.startswith("price not in evidence") for p in check("It costs under Rs 5,000" + CITED, KIT, KQ, form=form))
    cheap = {**KIT, "price": "Rs 4,200"}
    assert check("It costs under Rs 5,000" + CITED, cheap, KQ, form=form) == []
    assert check("It fits your 5k budget" + CITED, cheap, KQ, form=form) == []     # the parent wrote "under 5k"


def test_write_passes_the_form_to_the_claim_check(monkeypatch):
    monkeypatch.setattr(writer, "_write_llm", lambda request, ev: ("Your 9 year old will enjoy it" + CITED,
                                                                    {"tokens_in": 10, "tokens_out": 5, "usd": 0.001}))
    out = writer.write("a science kit for my 9 year old, under Rs 7,000", FORM, KIT, KQ, how="llm")
    assert out["problems"] == [] and out["source"] == "llm" and out["usd"] == 0.001


def test_constraint_claims_need_evidence():
    from toyrec.explain.writer import constraint_problems
    f = {"title": "Race Track Set", "category": "Vehicles", "age": "3-8 years", "price": "Rs 4,500", "rating": "4.6/5 from 1,200 ratings"}
    q = [{"id": "R1", "text": "My 4 year old plays with it every day."}]
    assert constraint_problems("It has no small parts and needs no batteries [R1].", f, q) == [
        "unsupported small_parts claim", "unsupported batteries claim"]
    assert constraint_problems("It is not noisy and safe for toddlers [R1].", f, q)
    q2 = [{"id": "R1", "text": "No batteries needed and there are no small parts, very safe."}]
    assert constraint_problems("A parent says it needs no batteries and has no small parts [R1].", f, q2) == []
    assert constraint_problems("A parent says their child plays with it every day [R1].", f, q) == []


def test_constraint_polarity_hedges_and_electronic():
    from toyrec.explain.writer import constraint_problems
    f = {"title": "Peg Blocks", "category": "Baby & Toddler Toys", "age": "1-3 years", "price": "Rs 3,000", "rating": "4.5/5 from 900 ratings"}
    warn = [{"id": "R1", "text": "Not safe for kids under 3, the pegs are a choking hazard."}]
    assert "unsupported small_parts claim" in constraint_problems("These have no small parts [R1].", f, warn)   # K9
    ok = [{"id": "R1", "text": "Great quality, there are no small parts at all."}]
    assert constraint_problems("A parent says there are no small parts [R1].", f, ok) == []
    hedged = "The listing doesn't say whether it is safe to chew, so please check the details [R1]."
    assert constraint_problems(hedged, f, ok) == []                                                          # K2
    assert "unsupported screens claim" in constraint_problems("This drawing tablet is not electronic [R1].", f, ok)  # K3


def test_citation_fragments_join_previous_sentence():
    from toyrec.explain.writer import _hypothesis, _sentences
    assert _sentences("It beats other cardboard puzzles [R3]. [R1]") == ["It beats other cardboard puzzles [R3]. [R1]"]
    assert _sentences("It is sturdy. [R1] Kids love it [R2].") == ["It is sturdy.", "[R1] Kids love it [R2]."]
    assert _hypothesis("[R1] says it is sturdy.") == "A reviewer says it is sturdy."
    assert _hypothesis("[R1] Kids love it [R2].") == "Kids love it ."
