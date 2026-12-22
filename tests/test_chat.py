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
    assert ft.writer_opts["guard"] == "quote_repair" and chat.serving_system(m, "local").writer_opts.get("guard") == "quote_repair"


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


# ------------------------------------------------------------------------------------------------ natural chat (v2)
import re  # noqa: E402


@pytest.mark.parametrize("text,lang", [("My son is 5 and loves cars", "english"), ("5 year puthata car ekak oni", "singlish"),
                                       ("4000ta adu ekak", "singlish"), ("අවුරුදු 3 දුවට බෝනික්කෙක් ඕන", "sinhala"),
                                       ("does the second one need batteries?", "english")])
def test_language_of_a_message(text, lang):
    assert chat.language(text) == lang


def test_language_keeps_the_conversation_language_for_numbers_only():
    assert chat.language("3000", "singlish") == "singlish" and chat.language("2500/-", "sinhala") == "sinhala"


def test_phrases_exist_in_three_languages_and_fall_back_to_english():
    for lang in ("english", "singlish", "sinhala"):
        for key in ("welcome", "ask_age", "need_more", "store", "nothing", "goodbye"):
            assert chat.phrase(key, lang)
    assert chat.phrase("welcome", "sinhala") != chat.phrase("welcome", "english")
    assert chat.phrase("stock_unknown", "sinhala", title="X") == chat.phrase("stock_unknown", "english", title="X")


@pytest.mark.parametrize("text,key,lang", [("hi", "welcome", "english"), ("ayubowan", "welcome", "english"), ("හායි", "welcome", "sinhala"),
                                           ("ස්තූතියි", "goodbye", "sinhala"), ("", "empty", "english")])
def test_natural_greeting_and_thanks_in_the_parents_language(text, key, lang):
    r = chat.respond(text, chat.Session(), system=None, natural=True)
    assert r["type"] == "prompt" and r["message"] == chat.phrase(key, lang) and r["lang"] == lang


def test_lead_in_is_built_from_the_form_and_varies_with_the_seed():
    f = F(child_age_years=5, budget_max_lkr=5000, interests=["cars"])
    a, b = chat.lead_in(f, 3, "english", [], False, 0), chat.lead_in(f, 3, "english", [], False, 1)
    assert a != b and all("5-year-old" in x and "cars" in x and "5,000" in x and "three" in x for x in (a, b))
    assert "18-month-old" in chat.lead_in(F(child_age_years=1.5), 3, "english", [], False, 0)
    assert "never the age" in chat.lead_in(f, 3, "english", [], True, 0)
    assert "the budget" in chat.lead_in(f, 3, "english", ["budget_max_lkr"], False, 0)
    assert "Awurudu 5" in chat.lead_in(f, 3, "singlish", [], False, 0) and "අවුරුදු 5" in chat.lead_in(f, 3, "sinhala", [], False, 0)


def test_refs_numbers_ordinals_and_out_of_range():
    s = chat.Session(ranked=["a", "b", "c", "d"], shown=3, page=[])
    assert chat.refs("how much is number 2?", s) == ([2], False)
    assert chat.refs("compare 1 and 3", s) == ([1, 3], False)
    assert chat.refs("tell me about the second one", s) == ([2], False) and chat.refs("deweni eka kiyada", s) == ([2], False)
    assert chat.refs("දෙවෙනි එකේ මිල කීයද", s) == ([2], False) and chat.refs("the last one", s) == ([3], False)
    assert chat.refs("the fourth one", s) == ([], True) and chat.refs("#7", s) == ([], True)


@pytest.fixture
def shown():
    """A conversation in which three toys were recommended (rule system, no model)."""
    if not _data():
        pytest.skip("needs the processed dataset")
    from toyrec.systems import SYSTEMS
    s, system = chat.Session(), SYSTEMS["M_rules_final"]
    r = chat.respond("My son is 5 and loves cars, under Rs 5,000", s, system, natural=True)
    assert r["type"] == "recommendation" and r["intent"] == "recommend" and len(r["products"]) == 3
    return s, system, r


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def test_session_remembers_the_shown_products_by_id_only(shown):
    s, _, r = shown
    assert s.ranked == r["ranked"] and s.shown == 3 and s.page == r["ranked"][:3]
    assert all(isinstance(v, (str, int, float, list, type(None))) or isinstance(v, F) for v in vars(s).values())
    assert not any(isinstance(v, str) and "son" in v for v in vars(s).values())          # no message text is kept


def test_recommendation_has_a_lead_in_and_quick_replies(shown):
    _, _, r = shown
    assert "5-year-old" in r["message"] and r["lang"] == "english"
    labels = [x["label"] for x in r["suggestions"]]
    assert "More options" in labels and "Start over" in labels and all(x["message"] for x in r["suggestions"])


@pytest.mark.parametrize("text,intent,field", [("how much is number 2?", "price", "price"), ("what ages is number 2 for?", "age", "age"),
                                               ("what is the rating of number 2", "rating", "rating"), ("2 eka kiyada", "price", "price")])
def test_follow_up_answers_come_from_the_catalogue_row(shown, text, intent, field):
    from toyrec.explain import evidence
    s, system, first = shown
    r = chat.respond(text, s, system, natural=True)
    f = evidence.facts(first["ranked"][1])
    assert r["type"] == "answer" and r["intent"] == intent and s.form is not None
    assert r["facts_used"] == [{"id": first["ranked"][1], "field": field, "value": f[field]}]
    value = (f[field] or "").replace(" years", "")
    assert value in r["message"]
    allowed = _numbers(" ".join(str(v) for v in f.values() if v)) | {"2"}
    assert _numbers(r["message"]) <= allowed                    # only numbers of the catalogue row (and the toy's number)


def test_follow_up_stock_batteries_about_and_why(shown):
    from toyrec.explain import evidence
    s, system, first = shown
    f = evidence.facts(first["ranked"][0])
    r = chat.respond("is number 1 in stock?", s, system, natural=True)
    assert r["type"] == "answer" and r["intent"] == "stock" and r["facts_used"][0]["field"] == "in_stock"
    r = chat.respond("does number 1 need batteries?", s, system, natural=True)
    assert r["type"] == "answer" and r["intent"] == "batteries"
    r = chat.respond("tell me more about number 1", s, system, natural=True)
    assert r["intent"] == "about" and f["rating"] in r["message"] and f["age"].replace(" years", "") in r["message"]
    r = chat.respond("why number 1?", s, system, natural=True)
    assert r["intent"] == "why" and all(q["text"] in r["message"] for q in r["quotes"])
    assert [u["field"] for u in r["facts_used"]] == ["review"] * len(r["quotes"])


def test_superlatives_and_compare(shown):
    from toyrec.explain import evidence
    s, system, first = shown
    facts = [evidence.facts(a) for a in first["ranked"][:3]]
    priced = [f for f in facts if f["price"]]
    cheapest = min(priced, key=lambda f: float(re.sub(r"[^\d.]", "", f["price"])))
    r = chat.respond("which is the cheapest?", s, system, natural=True)
    assert r["intent"] == "cheapest" and cheapest["price"] in r["message"] and r["products"][0]["id"] == cheapest["asin"]
    r = chat.respond("which one is best rated", s, system, natural=True)
    assert r["intent"] == "best_rated" and r["type"] == "answer"
    r = chat.respond("compare 1 and 3", s, system, natural=True)
    assert r["intent"] == "compare" and [p["rank"] for p in r["products"]] == [1, 3]
    assert facts[0]["rating"] in r["message"] and facts[2]["rating"] in r["message"]


def test_unknown_reference_asks_which_one(shown):
    s, system, _ = shown
    r = chat.respond("tell me more about the fourth one", s, system, natural=True)
    assert r["type"] == "prompt" and r["intent"] == "bad_reference" and "3" in r["message"]


def test_more_options_pages_through_the_stored_ranking(shown):
    s, system, first = shown
    r = chat.respond("more options", s, system, natural=True)
    assert r["type"] == "recommendation" and r["intent"] == "more"
    assert [p["id"] for p in r["products"]] == first["ranked"][3:6] and [p["rank"] for p in r["products"]] == [4, 5, 6]
    assert s.shown == 6 and all(p["text"] for p in r["products"])
    r = chat.respond("how much is number 5", s, system, natural=True)
    assert r["intent"] == "price" and r["products"][0]["id"] == first["ranked"][4]
    while s.shown < len(s.ranked):
        chat.respond("show me more", s, system, natural=True)
    r = chat.respond("anything else", s, system, natural=True)
    assert r["type"] == "prompt" and r["message"] == chat.phrase("no_more", "english")


def test_refinements_still_go_to_the_reader(shown):
    s, system, _ = shown
    r = chat.respond("under 2000", s, system, natural=True)
    assert r["type"] == "recommendation" and r["form"]["budget_max_lkr"] == 2000 and r["form"]["child_age_years"] == 5
    assert "budget_max_lkr" not in r["carried"] and "child_age_years" in r["carried"]
    r = chat.respond("and no batteries", s, system, natural=True)
    assert r["type"] == "recommendation" and "batteries" in r["form"]["avoid"]


def test_store_question_and_start_over_in_natural_mode(shown):
    s, system, _ = shown
    before = s.form
    r = chat.respond("delivery kiyada", s, system, natural=True)
    assert r["type"] == "prompt" and r["intent"] == "store" and s.form == before
    r = chat.respond("start over", s, system, natural=True)
    assert r["intent"] == "reset" and s.form is None and s.ranked == [] and s.shown == 0
    r = chat.respond("more options", s, system, natural=True)
    assert r["type"] == "prompt" and r["intent"] == "no_products"


def test_natural_mode_reports_status_and_keeps_the_ranking_of_the_legacy_path():
    if not _data():
        pytest.skip("needs the processed dataset")
    from toyrec.systems import SYSTEMS
    system, stages = SYSTEMS["M_rules_final"], []
    text = "My son is 5 and loves cars, under Rs 5,000"
    new = chat.respond(text, chat.Session(), system, natural=True, on_status=stages.append)
    old = chat.respond(text, chat.Session(), system)
    assert stages == ["reading", "searching", "writing"]
    assert new["ranked"] == old["ranked"] and new["form"] == old["form"]
    assert [p["text"] for p in new["products"]] == [p["text"] for p in old["products"]]
    assert "intent" not in old and old["message"] == "Here are three toys that fit what you asked for."      # legacy reply unchanged


def test_natural_mode_asks_for_the_age_in_the_parents_language():
    if not _data():
        pytest.skip("needs the processed dataset")
    from toyrec.systems import SYSTEMS
    s = chat.Session()
    r = chat.respond("puthata remote car ekak oni", s, SYSTEMS["M_rules_final"], natural=True)
    assert r["type"] == "prompt" and r["intent"] == "ask_age" and r["message"] == chat.phrase("ask_age", "singlish") and s.form is not None
