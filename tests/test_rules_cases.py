"""Regression tests for the rule-based extractor (code review findings C21, C22, C24, C25, C26, C32).

Inputs are the review's failure scenarios and generic examples; none is taken from the evaluation queries.
"""
import pytest

from toyrec.extract import rules


# C21: the article "a" is not the number 1, so "he is a big fan" is no age and a later stated age still counts.
@pytest.mark.parametrize("text,age", [
    ("he is a huge Lego fan", None),
    ("Gift for my nephew, he is a huge Lego fan, under Rs 5000", None),
    ("my son is a big fan of cars, he is 5", 5.0),
    ("My daughter is a Frozen fan and she's 6", 6.0),
    ("my daughter is a toddler", 2.0),
    ("she is a newborn", 0.25),
    ("Christmas and birthday gift for my son, he is 6", 6.0),
    ("a fun game for all ages a family can play together, my son is 9", 9.0),
    ("my son is 8, looking for a yo-yo", 8.0),
    ("my son is one of the biggest Lego fans, he is 9", 9.0),
    ("he is a year old", 1.0),                   # "a" still counts right before a unit and "old"
    ("gift for a month-old baby", 0.08),
])
def test_article_a_is_not_age_one(text, age):
    assert rules.extract_age(text) == age


# C22: every mention is read and the earliest number wins (not the months pattern); "ago" and "for N months"
# durations are not ages; "N years (and) M months" is folded into one age.
@pytest.mark.parametrize("text,age", [
    ("my daughter is 2 years and 3 months", 2.25),
    ("he is 3 years 6 months old", 3.5),
    ("a car for my 1 year 3 month old son", 1.25),
    ("My 4 year old has wanted a bike for 6 months", 4.0),
    ("he has wanted a bike for 6 months, he is 4", 4.0),
    ("we have shopped here for 2 years, my 18 month old loves music", 1.5),
    ("she turned 3 a month ago", 3.0),
    ("We moved here two months ago, my son is 4", 4.0),
    ("He's been asking for a drum kit for a year, he is 7", 7.0),
    ("Over 20 years we have shopped here; gift for my 4 year old", 4.0),
    # readings that must not change
    ("gift for an 18 month old baby girl", 1.5),
    ("toy for 6 months baby", 0.5),
    ("a toy for 5 years", 5.0),
    ("gift for 8yo", 8.0),
    ("toys for 3 year olds", 3.0),
    ("a present for my 40 year old husband", None),
])
def test_age_mentions_ranked_by_position(text, age):
    assert rules.extract_age(text) == age


# C24: product-type keywords match their plural, and the first keyword is found by whole-word position.
@pytest.mark.parametrize("text,product_type", [
    ("walkie talkies for my two boys", "electronics"),
    ("hand puppets for a puppet show at home", "pretend_play"),
    ("arts and crafts set for my niece", "arts_crafts"),
    ("costumes for a dress-up party", "pretend_play"),
    ("toy robots for my son", "stem"),
    ("teddies for my niece", "plush"),
    ("puzzles for my son, he is 6", "puzzles"),
    ("Card game for a 9 year old, or a remote control car", "games"),   # "car" inside "card" is no match
    ("party games and art supplies", "games"),                          # "art" inside "party" is no match
    ("she cares a lot about her dolls", "dolls"),
    # a plural that states an interest or an avoid is not a request for that kind of toy
    ("a gift for my 6 year old, she loves puzzles", None),
    ("something for my nephew, he is into trains and robots", None),
    ("something for a 3 year old, no electronics or screens please", None),
    ("no tablets please", None),
])
def test_product_type_plurals_and_position(text, product_type):
    assert rules.extract_type(text) == product_type


# C25: counts and ages are not rupees, a rejected match does not stop the search, and a range gives its upper end.
@pytest.mark.parametrize("text,budget", [
    ("jigsaw puzzle under 500 pieces for my 8 year old", None),
    ("puzzle up to 300 pieces", None),
    ("a jigsaw, up to 300-piece", None),
    ("a building set with up to 500 bricks", None),
    ("toys for under 5 year olds, budget 3000", 3000.0),
    ("board game for up to 4 players, budget 5000", 5000.0),
    ("my son is under 2, looking for something below 2000", 2000.0),
    ("budget Rs 3000-5000", 5000.0),
    ("between Rs 2,000 and Rs 4,000", 4000.0),
    ("between 4000 and 6000", 6000.0),
    ("between 4000 and 6000 rupees", 6000.0),
    ("Rs 5-6k?", 6000.0),
    ("Budget 8-9k", 9000.0),
    ("Rs 3000 to 3500 maybe", 3500.0),
    ("LKR 3000 \u2013 5000", 5000.0),
    ("Rs 3000 and 2 dolls", 3000.0),
    ("under Rs 3000 and 4 year old", 3000.0),
    ("numbers 1 to 100", None),
    ("between 3 and 5 years old", None),
    ("max 3k rupees", 3000.0),
])
def test_budget_quantities_and_ranges(text, budget):
    assert rules.extract_budget(text) == budget


# C26: an age word inside a toy or character name does not describe the child.
@pytest.mark.parametrize("text,age", [
    ("baby doll for my niece", None),
    ("Baby Shark plush for my son", None),
    ("Baby Yoda plush", None),
    ("a baby alive doll for my granddaughter", None),
    ("newborn doll for my daughter", None),
    ("my daughter loves baby animals", None),
    ("a reborn baby for my granddaughter", None),
    ("my preschooler wants a baby doll", 4.0),
    ("a toddler who loves her baby dolls", 2.0),
    ("a baby toy for my toddler", 2.0),
    ("I need a toddler toy for my baby", 0.75),
    # age words that do describe the child still count
    ("gift for a baby", 0.75),
    ("baby doll for my baby", 0.75),
    ("my baby loves Baby Shark", 0.75),
    ("her baby brother needs a toy", 0.75),
    ("toddler toys please", 2.0),
    ("Toddler son loves trucks", 2.0),
    ("tween girl who likes art", 11.0),
    ("newborn gift set", 0.25),
    ("gift for an infant", 0.5),
])
def test_age_words_only_when_they_describe_the_child(text, age):
    assert rules.extract_age(text) == age


# C32: negations are whole words with a bounded scope; "quiet" describing the child is not a noise constraint.
@pytest.mark.parametrize("text,avoid", [
    ("something not age appropriate is a no", []),
    ("nothing that is not approved for kids", []),
    ("a toy piano app", []),
    ("not a tabletop game", []),
    ("my daughter loves dino slime", []),
    ("volcano slime kit", []),
    ("no gift message needed", []),
    ("my son is very quiet and shy", []),
    ("he is a quiet kid who loves trains", []),
    ("he does not mind loud toys", []),
    # stated constraints are still read
    ("no apps or tablets", ["screens"]),
    ("we cannot have screens at home", ["screens"]),
    ("no screen time please", ["screens"]),
    ("Need a quiet strategy game", ["noise"]),
    ("toys for my daughter's quiet time", ["noise"]),
    ("not too loud please", ["noise"]),
    ("no painting kits", ["mess"]),
    ("no glittery stuff", ["mess"]),
    ("mess-free please", ["mess"]),
    ("Nothing with small parts please, no batteries", ["batteries", "small_parts"]),
])
def test_avoid_word_boundaries_and_scope(text, avoid):
    assert rules.extract_avoid(text) == avoid


def test_full_form_for_review_scenario():
    f = rules.extract("Gift for my nephew, he is a huge Lego fan, under Rs 5000")
    assert f.child_age_years is None
    assert f.budget_max_lkr == 5000
    assert f.product_type == "building"
    assert f.avoid == []


@pytest.mark.parametrize("text,age", [
    ("gift for my 5 year old and my 8 month old", 0.67),
    ("two boys, a 9 year old and a 6 year old", 6.0),
    ("my 4 year old has wanted a bike for 6 months", 4.0),   # a duration is not a sibling
    ("my 3 year old son", 3.0),
])
def test_youngest_child_wins_when_several_ages(text, age):
    assert rules.extract_age(text) == age
