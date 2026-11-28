"""Review quotes: HTML is cleaned before sentence splitting (code review C30) and 4-5 star reviews come first (C31)."""
import pandas as pd
import pytest

from toyrec.explain import evidence
from toyrec.extract.schema import PreferenceForm


def _reviews(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["rating", "text", "helpful_vote", "verified_purchase"])


@pytest.fixture
def catalogue(monkeypatch):
    data: dict[str, pd.DataFrame] = {}
    monkeypatch.setattr(evidence, "reviews_by_product", lambda: data)
    return data


def test_clean_review_handles_line_breaks_and_entities():
    raw = "Sturdy pieces.<br /><br />My son calls it &#34;the best&#34; set &amp; plays<br />with it daily."
    assert evidence.clean_review(raw) == 'Sturdy pieces.\nMy son calls it "the best" set & plays with it daily.'
    assert evidence.clean_review("one<BR>two<br/><br>three") == "one two\nthree"
    assert evidence.clean_review(None) == ""


def test_quotes_have_no_markup_and_split_at_paragraph_breaks(catalogue):
    catalogue["A1"] = _reviews([(5, "The track pieces snap together firmly and never fall apart (we checked twice)<br /><br />"
                                    "The cars are fast and my &#34;speed fan&#34; races them every single day.", 3, True)])
    qs = evidence.quotes("A1", "fast race cars for my son", PreferenceForm(interests=["cars"]))
    assert [q["text"] for q in qs] == ['The cars are fast and my "speed fan" races them every single day.',
                                       "The track pieces snap together firmly and never fall apart (we checked twice)"]


def test_a_single_line_break_does_not_cut_a_sentence(catalogue):
    catalogue["A1"] = _reviews([(5, "My two year old granddaughter<br />loves pushing the little cars around the track.", 0, True)])
    qs = evidence.quotes("A1", "cars", PreferenceForm())
    assert [q["text"] for q in qs] == ["My two year old granddaughter loves pushing the little cars around the track."]


def test_positive_reviews_come_first_even_with_less_overlap(catalogue):
    catalogue["A1"] = _reviews([
        (2, "My daughter loves dinosaurs but this dinosaur puzzle broke on the first day.", 30, True),
        (4, "Sturdy wooden pieces that survive being thrown around the playroom.", 0, False),
        (3, "The dinosaur puzzle is fine for a daughter who loves dinosaurs, just a bit small.", 10, True),
    ])
    qs = evidence.quotes("A1", "dinosaur puzzle for my daughter who loves dinosaurs", PreferenceForm(interests=["dinosaurs"]))
    assert qs[0] == {"id": "R1", "text": "Sturdy wooden pieces that survive being thrown around the playroom.", "rating": 4}
    assert [q["rating"] for q in qs] == [4, 2, 3]       # lower-rated sentences only fill the remaining slots, by score


def test_positive_reviews_are_ranked_by_score_among_themselves(catalogue):
    catalogue["A1"] = _reviews([
        (5, "A lovely set of wooden blocks in bright and cheerful colours.", 0, False),
        (5, "Our daughter builds dinosaur parks with these blocks every afternoon.", 5, True),
        (1, "The dinosaur blocks arrived chipped and my daughter was so disappointed.", 40, True),
    ])
    qs = evidence.quotes("A1", "dinosaur blocks for my daughter", PreferenceForm())
    assert [q["rating"] for q in qs] == [5, 5, 1]
    assert qs[0]["text"].startswith("Our daughter builds dinosaur parks")
