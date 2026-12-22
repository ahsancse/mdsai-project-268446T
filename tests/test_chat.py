"""Chat layer: routing, follow-up memory and the reply object (no models: the rule reader and the template)."""
import pytest

from toyrec import chat
from toyrec.extract.schema import PreferenceForm as F


def test_merge_first_turn_keeps_the_form():
    f = F(child_age_years=5, interests=["cars"])
    assert chat.merge(None, f) == (f, [])


def test_merge_follow_up_carries_unstated_fields():
    prev = F(child_age_years=5, budget_max_lkr=5000, interests=["cars"], product_type="vehicles", avoid=["small_parts"])
    merged, carried = chat.merge(prev, F(budget_max_lkr=2000))
    assert merged == F(child_age_years=5, budget_max_lkr=2000, interests=["cars"], product_type="vehicles", avoid=["small_parts"])
    assert carried == ["child_age_years", "interests", "product_type", "avoid"]


def test_merge_new_topic_replaces_interests_and_type_but_keeps_age_and_avoid():
    prev = F(child_age_years=5, interests=["cars"], product_type="vehicles", avoid=["noise"])
    merged, carried = chat.merge(prev, F(interests=["dolls"], product_type="dolls", avoid=["batteries"]))
    assert merged.interests == ["dolls"] and merged.product_type == "dolls" and merged.child_age_years == 5
    assert merged.avoid == ["batteries", "noise"] and carried == ["child_age_years", "avoid"]


def test_merge_restated_value_wins():
    merged, carried = chat.merge(F(child_age_years=5, budget_max_lkr=5000), F(child_age_years=7))
    assert merged.child_age_years == 7 and merged.budget_max_lkr == 5000 and carried == ["budget_max_lkr"]


@pytest.mark.parametrize("text", ["hi", "Hello!", "ayubowan", "හායි"])
def test_greeting_is_answered_without_the_pipeline(text):
    s = chat.Session()
    r = chat.respond(text, s, system=None)
    assert r["type"] == "prompt" and r["message"] == chat.WELCOME and s.form is None and s.turns == 1


@pytest.mark.parametrize("text,msg", [("", chat.EMPTY), ("   ", chat.EMPTY), ("thanks", chat.GOODBYE), ("ස්තූතියි", chat.GOODBYE)])
def test_empty_and_thanks(text, msg):
    assert chat.respond(text, chat.Session(), system=None)["message"] == msg


def test_is_empty():
    assert chat.is_empty(F()) and not chat.is_empty(F(avoid=["noise"]))


def _data():
    from toyrec.config import DATA
    return (DATA / "products.parquet").exists()


@pytest.mark.skipif(not _data(), reason="needs the processed dataset")
def test_two_turn_conversation_with_the_rule_system():
    from toyrec.systems import SYSTEMS
    s, system = chat.Session(), SYSTEMS["M_rules_final"]
    r1 = chat.respond("My son is 5 and loves cars, under Rs 5,000", s, system)
    assert r1["type"] == "recommendation" and len(r1["products"]) == 3 and r1["carried"] == []
    assert r1["form"]["child_age_years"] == 5 and r1["form"]["budget_max_lkr"] == 5000
    assert all(p["text"] and p["evidence"] is not None and p["own_text"] is False for p in r1["products"])
    assert r1["tokens"]["cloud"] == 0 and r1["timings"]["total_s"] >= 0
    r2 = chat.respond("under 2000", s, system)
    assert r2["form"]["budget_max_lkr"] == 2000 and r2["form"]["child_age_years"] == 5
    assert "child_age_years" in r2["carried"] and s.turns == 2


@pytest.mark.skipif(not _data(), reason="needs the processed dataset")
def test_unreadable_message_asks_for_more():
    from toyrec.systems import SYSTEMS
    s = chat.Session()
    r = chat.respond("what is your delivery charge", s, SYSTEMS["M_rules_final"])
    assert r["type"] == "prompt" and r["message"] == chat.STORE and s.form is None
    assert chat.respond("something nice please", chat.Session(), SYSTEMS["M_rules_final"])["message"] == chat.NEED_MORE


@pytest.mark.skipif(not _data(), reason="needs the processed dataset")
def test_unreadable_follow_up_does_not_trigger_a_new_recommendation():
    from toyrec.systems import SYSTEMS
    s, system = chat.Session(), SYSTEMS["M_rules_final"]
    chat.respond("My son is 5 and loves cars, under Rs 5,000", s, system)
    before = s.form
    r = chat.respond("what is your delivery charge", s, system)
    assert r["type"] == "prompt" and r["message"] == chat.STORE and "products" not in r and s.form == before
    r = chat.respond("hmm ok", s, system)
    assert r["message"] == chat.UNCLEAR_FOLLOW_UP and s.form == before


def test_serving_system_uses_the_template_on_the_local_dataset():
    from toyrec.systems import SYSTEMS
    m = SYSTEMS["M_slm_final"]
    assert chat.serving_system(m, "local", "template").explainer == "template"
    assert chat.serving_system(m, "amazon", "model").explainer == "slm" and chat.serving_system(m, "local").extractor == m.extractor
    ft = chat.serving_system(m, "amazon", "finetuned")
    assert ft.explainer == "slm" and ft.writer_opts["adapter"] and ft.writer_opts["prompt"] == "ft"


@pytest.mark.parametrize("text,store", [("how much is delivery to Kandy", True), ("delivery kiyada", True), ("delivery charge kohomada", True), ("can I pay cash on delivery", True),
                                        ("remote car for a 5 year old, delivery to Kandy?", False), ("5 year puthata car ekak kiyada", False),
                                        ("looking for something nice for my niece, she just started walking, can you deliver to Galle by Friday", False)])
def test_store_questions_are_routed_only_when_there_is_no_toy_request(text, store):
    assert chat.is_store_question(text) is store


@pytest.mark.skipif(not _data(), reason="needs the processed dataset")
def test_no_age_asks_for_the_age_and_keeps_the_rest():
    from toyrec.systems import SYSTEMS
    s, system = chat.Session(), SYSTEMS["M_rules_final"]
    r = chat.respond("a puzzle under Rs 3,000 please", s, system)
    assert r["type"] == "prompt" and r["message"] == chat.ASK_AGE and "products" not in r and s.form.budget_max_lkr == 3000
    r = chat.respond("she is 6 years old", s, system)
    assert r["type"] == "recommendation" and r["form"]["child_age_years"] == 6 and r["form"]["budget_max_lkr"] == 3000


def test_chat_readings_are_never_written_to_the_extraction_cache(monkeypatch):
    """The chat service promises that no message text is stored: store=False must keep the cache untouched."""
    from toyrec import pipeline
    from toyrec.extract import cache, slm
    monkeypatch.setattr(slm, "extract", lambda text, opts=None: (F(child_age_years=5), {"latency_s": 0.1}))
    monkeypatch.setattr(cache, "put", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cache written")))
    form, _ = pipeline.extract("a toy for my 5 year old", "slm", use_cache=False, store=False)
    assert form.child_age_years == 5
    with pytest.raises(AssertionError, match="cache written"):
        pipeline.extract("a toy for my 5 year old", "slm", use_cache=False)
