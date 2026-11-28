import re

import numpy as np
import pandas as pd
import pytest

from toyrec.config import DATA, load
from toyrec.extract.schema import AVOIDS, PRODUCT_TYPES, PreferenceForm
from toyrec.retrieval import filters


def frame(*texts, **cols):
    """Products with the given own text (doc_text): ages 3-9, unknown price, empty batteries field unless overridden."""
    n = len(texts)
    df = pd.DataFrame({"doc_text": list(texts), "age_min_years": [3.0] * n, "age_hi": [9.0] * n,
                       "price": [np.nan] * n, "batteries_required": [None] * n})
    for k, v in cols.items():
        df[k] = v
    return df


def ok(text, avoid, interests=(), **cols):
    return bool(filters.avoid_ok(frame(text, **cols), [avoid], interests)[0])


@pytest.mark.parametrize("avoid,text", [
    ("screens", "Happy kids! Approximately 10 cm, age-appropriate, approved, for doctor appointments"),  # 'app'
    ("screens", "A classic tabletop game"),                                                              # 'tablet'
    ("noise", "Funko cloud cats mystery figure"),                                                        # 'loud'
    ("mess", "Blows thousands of bubbles per minute"),                                                   # 'sand'
    ("mess", "A slim board that fits in a backpack"),                                                    # 'slime'
])
def test_parts_of_other_words_do_not_match(avoid, text):
    assert ok(text, avoid)


@pytest.mark.parametrize("avoid,text", [
    ("screens", "Works with the free app"), ("screens", "Unlock levels in the apps"), ("screens", "Bright touchscreen"),
    ("screens", "Two LCD screens"), ("screens", "Connects to tablets over Bluetooth"),
    ("noise", "Very loud siren"), ("noise", "Gets louder as you squeeze"), ("noise", "A noisy rattle"),
    ("noise", "Realistic sound-effects"),
    ("mess", "Makes fluffy slime"), ("mess", "Glittery stickers"), ("mess", "Six paints and a brush"),
    ("mess", "Finger painting kit"),
    ("small_parts", "Contains a small part"), ("small_parts", "Choking hazard"), ("small_parts", "Tiny pieces inside"),
    ("batteries", "Requires 2 AA batteries"), ("batteries", "Requires 6aa batteries"),
    ("batteries", "Includes 3xaaa batteries"), ("batteries", "Battery-operated drill"),
    ("batteries", "Uses 3 LR44 button cells"), ("batteries", "Rechargeable lithium battery"),
    ("batteries", "Batteries not included"),
])
def test_whole_words_and_their_inflections_match(avoid, text):
    assert not ok(text, avoid)


@pytest.mark.parametrize("avoid,text", [
    ("screens", "Screen-free coding robot"), ("screens", "Screen- free coding"), ("screens", "Screen free fun"),
    ("screens", "Screen–free play"),
    ("screens", "No phone or tablet required"), ("screens", "No app or tablet required"),
    ("screens", "Keeps kids busy while reducing their screen time"), ("screens", "Turn off the screens and play"),
    ("screens", "Keep kids away from screens"), ("screens", "Hours of off-screen play"),
    ("small_parts", "Safe for babies, no small parts"), ("small_parts", "Does not contain small pieces"),
    ("small_parts", "Free of choking hazards"),
    ("batteries", "Friction powered, no batteries required"), ("batteries", "Does not require batteries"),
    ("batteries", "Never needs batteries"),
    ("noise", "Volume control so it won't be too loud"), ("noise", "Not noisy at all"),
    ("mess", "Glitter-free craft kit"), ("mess", "No paint or glue needed"),
    ("mess", "A tidy alternative to modeling clay or slime"),
])
def test_negated_mentions_are_ignored(avoid, text):
    assert ok(text, avoid)


@pytest.mark.parametrize("avoid,text", [
    ("mess", "No mess, but includes glitter"),                         # 'but' and the comma end the clause
    ("mess", "When not in use, put the slime back in the jar"),
    ("mess", "Non-sticky slime"),                                       # 'non' negates only the word it is attached to
    ("small_parts", "Not suitable for children under 3 years due to small parts"),     # cue too far away
    ("small_parts", "WARNING: CHOKING HAZARD - Small parts. Not for children under 3 yrs."),
    ("screens", "Not only will the LED screen light up"),               # idiom, not a negation
    ("screens", "✔ No batteries needed ✔ App controlled"),              # bullets end a clause
    ("small_parts", "Needs 2 AA batteries（not included） choking hazard"),
])
def test_negation_stays_in_its_clause_and_window(avoid, text):
    assert not ok(text, avoid)


@pytest.mark.parametrize("avoid,text", [
    ("mess", "Wooden puzzle painted with non-toxic, water-based paint"),   # a painted finish is not a paint activity
    ("mess", "Hand-painted wooden figures"),
    ("noise", "L.O.L. means laugh out loud"),
    ("screens", "Characters straight from the big screen"),
    ("screens", "Dress with a screen-printed logo"),
])
def test_other_senses_of_a_term_do_not_count(avoid, text):
    assert ok(text, avoid)


def test_objects_parents_ask_for_are_not_avoid_terms():
    assert ok("Musical toy that plays music and animal sounds", "noise")
    assert ok("Kinetic sand with play dough tools", "mess")
    terms = load("taxonomy")["avoid_terms"]
    for avoid, words in {"noise": ["music", "sounds"], "mess": ["sand", "dough"]}.items():
        assert not any(re.fullmatch(t, w) for t in terms[avoid] for w in words)


def test_terms_named_by_the_interests_are_not_applied():
    p = frame("Fluffy slime kit", "Glitter art set", "Kinetic sand, 2 lb of moldable play sand")
    assert filters.avoid_ok(p, ["mess"]).tolist() == [False, False, True]
    assert filters.avoid_ok(p, ["mess"], ["slime"]).tolist() == [True, False, True]
    assert filters.avoid_ok(p, ["mess"], ["kinetic sand"]).tolist() == [False, False, True]
    form = PreferenceForm(avoid=["mess"], interests=["slime"])
    assert filters.mask(p, form).tolist() == [True, False, True]
    # an interest that negates the term does not name it
    assert not ok("Works with the free app", "screens", ["screen-free toys"])


def test_batteries_field_decides_when_filled():
    assert ok("Requires 2 AA batteries", "batteries", batteries_required="No")
    assert not ok("Wooden train", "batteries", batteries_required="Yes")
    assert ok("Wooden train", "batteries")
    assert not ok("Requires 2 AA batteries", "batteries")


def test_category_labels_are_not_product_text():
    p = frame("RC monster truck with a 2.4GHz remote control",
              search_text="rc truck. remote & app controlled vehicles & parts. rc truck with a remote")
    assert filters.avoid_ok(p, ["screens"]).tolist() == [True]
    assert not ok("App-controlled robot", "screens")
    old_style = pd.DataFrame({"search_text": ["works with the free app", "wooden blocks"]})   # no doc_text column
    assert filters.avoid_ok(old_style, ["screens"]).tolist() == [False, True]


def test_mask_keeps_its_signature():
    p = frame("Works with the free app", "Wooden blocks")
    form = PreferenceForm(child_age_years=5, avoid=["screens"])
    assert filters.mask(p, form).tolist() == [False, True]
    assert filters.mask(p, form, use_avoid=False).tolist() == [True, True]
    assert filters.avoid_ok(p, ["screens"]).tolist() == [False, True]        # interests stay optional
    assert filters.avoid_ok(p, []).tolist() == [True, True]
    assert filters.avoid_ok(frame(), ["screens"]).tolist() == []


def test_violations_share_per_constraint():
    rows = frame("Wooden blocks", "Comes with a free app", "Wooden puzzle", "Wooden train")
    rows["age_min_years"] = [3.0, 8.0, 3.0, 3.0]                       # row 1: too old for a 5 year old
    rows["age_hi"] = [9.0, 12.0, 9.0, 9.0]
    rows["price"] = [10.0, 10.0, 100.0, np.nan]                        # row 2: over budget; unknown price passes
    form = PreferenceForm(child_age_years=5, budget_max_lkr=20 * load("retrieval")["currency"]["lkr_per_usd"],
                          avoid=["screens"])
    v = filters.violations(rows, form)
    assert v == {"age": 0.25, "budget": 0.25, "avoid": 0.25, "any": 0.5}
    assert filters.violations(rows.iloc[:0], form) == {"age": 0.0, "budget": 0.0, "avoid": 0.0, "any": 0.0}
    assert filters.violations(rows, PreferenceForm())["any"] == 0.0
    slime = frame("Fluffy slime kit", "Glitter art set")
    assert filters.violations(slime, PreferenceForm(avoid=["mess"], interests=["slime"]))["avoid"] == 0.5


def test_taxonomy_config():
    taxo = load("taxonomy")
    assert set(taxo["avoid_terms"]) == set(AVOIDS)
    for terms in taxo["avoid_terms"].values():
        for t in terms:
            re.compile(t)
    assert isinstance(taxo["avoid_negation_window"], int)
    assert set(taxo["product_types"]) == set(PRODUCT_TYPES)
    leaves = taxo["preschool_leaf_types"]
    assert set(leaves.values()) <= set(PRODUCT_TYPES)
    assert leaves["Pre-Kindergarten Toys"] == "baby_toddler" and leaves["Learning"] == "stem"      # existing entries
    new = {"Role Play & Dress Up": "pretend_play", "Music & Sound": "baby_toddler", "Tools & Toolsets": "pretend_play",
           "Trains & Train Sets": "vehicles", "Push & Pull Toys": "baby_toddler",
           "Dishes, Pots, Pans & Tea Sets": "pretend_play", "Gardening": "outdoor", "Gyms & Tables": "baby_toddler",
           "Housekeeping": "pretend_play", "Mechanics": "pretend_play", "Electronic Learning Toys & Systems": "stem",
           "Video & DVD Players": "electronics", "Cash Registers": "pretend_play", "Blocks": "building",
           "Counting & Math": "stem", "Reading & Writing": "stem", "Dollhouse Sets": "dolls"}
    assert {k: leaves.get(k) for k in new} == new


@pytest.mark.skipif(not (DATA / "products.parquet").exists(), reason="needs processed data")
def test_catalogue_removal_shares_are_plausible():
    from toyrec.catalog import products
    p = products()
    share = {a: float((~filters.avoid_ok(p, [a])).mean()) for a in ("screens", "noise")}
    assert share["screens"] < 0.08 and share["noise"] < 0.05       # substring matcher: 32% and 12%
