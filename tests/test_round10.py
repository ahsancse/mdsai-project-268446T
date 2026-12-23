"""Round 10: checks of the modelled local reader data and the embedding variants (no model, no API)."""
import importlib.util
import sys
from pathlib import Path

import pytest

from toyrec.config import ROOT, load
from toyrec.extract.schema import PreferenceForm
from toyrec.retrieval import dense
from toyrec.systems import SYSTEMS

spec = importlib.util.spec_from_file_location("make_local", ROOT / "scripts" / "training_data" / "make_local_extractor_data.py")
m = importlib.util.module_from_spec(spec)
sys.modules["make_local"] = m
spec.loader.exec_module(m)


def test_script_check():
    assert m.script_ok("mage puthata car ekak oni", "singlish")
    assert not m.script_ok("මගේ පුතාට car එකක් ඕන", "singlish")
    assert m.script_ok("මගේ පුතාට කාර් එකක් ඕන 5000", "sinhala")
    assert m.script_ok("මගේ පුතාට remote car ekak ඕන", "mixed")
    assert not m.script_ok("only english here", "mixed")


def test_accept_needs_the_specified_facts(monkeypatch):
    monkeypatch.setattr(m.leakage, "leaks", lambda text, n=3: set())       # the checks below are not about the evaluation sets
    form = PreferenceForm(child_age_years=5, budget_max_lkr=3000, interests=["cars"])
    ok = {"language": "singlish", "age": 5.0, "budget": 3000.0}
    assert m.accept("nangige babata awurudu 5 xylophone ekak 3000 ta adu", form, ok, frozenset()) == ""
    assert m.accept("nangige babata awurudu 5 xylophone ekak", form, {**ok, "age": 6.0}, frozenset()) == "age_mismatch"
    assert m.accept("nangige babata awurudu 5 xylophone ekak", form, {**ok, "budget": 5000.0}, frozenset()) == "budget_mismatch"
    assert m.accept("පුතාට car ekak", form, ok, frozenset()) == "script"
    grams = frozenset({("මගේ", "පුතාට", "කාර්")})
    assert m.accept("මගේ පුතාට කාර් එකක් ඕන", form, {"language": "sinhala", "age": None, "budget": None}, grams) == "leak"


def test_specification_is_consistent_with_the_seed():
    import random
    cfg = load("round10")["data"]
    rng = random.Random(1)
    seed = {"title": "x", "subcategory": "y", "age_lo": 3.0, "age_hi": 6.0, "price_lkr": 4200.0}
    for _ in range(200):
        s = m.specify(seed, cfg, rng)
        assert s["age"] is None or 3 <= s["age"] <= 6
        assert s["budget"] is None or s["budget"] >= 4200
        assert s["language"] in cfg["language_share"] and s["words"] in m.BANDS


def test_dense_variants_and_systems():
    assert dense.settings()["model"] == load("retrieval")["dense"]["model"]
    ml = dense.settings("ml")
    assert ml["query_prefix"] == "query: " and ml["doc_prefix"] == "passage: " and ml["revision"]
    assert dense.path("ml").name == "dense_ml.npy" and dense.path().name == "dense.npy"
    with pytest.raises(ValueError):
        dense.settings("nope")
    assert SYSTEMS["M10_si_ml"].dense_variant == "ml" and SYSTEMS["M10_v5"].dense_variant == ""
    assert SYSTEMS["M10_v5_ml"].extractor_opts["adapter"] == "extractor_lora_local_v5"
    assert SYSTEMS["M_slm_si_final"].dense_variant == ""                  # existing systems are unchanged
    assert not Path(load("round10")["data"]["out"]).parts[0] == "eval"


def test_chat_routes_local_language_messages():
    """Message types of the founder's WhatsApp lead file (round 10): a question whether a toy can be charged is about
    the toy, not about delivery charges; a Sinhala or Singlish message that states an age or a budget is a request."""
    from toyrec import chat
    assert chat.is_store_question("Delivery charge eka kiyada?") and chat.is_store_question("COD thiyenawada?")
    assert chat.is_store_question("Delivery ගෙදරටම කරනවද?")
    assert not chat.is_store_question("මේක charge කරන්න පුළුවන්ද?") and not chat.is_store_question("Recharge karanna puluwanda?")
    assert chat.ATTRIBUTE["batteries"].search("Recharge karanna puluwanda?") and chat.ATTRIBUTE["batteries"].search("මේක charge කරන්න පුළුවන්ද?")
    for text in ("පුතාට අවුරුදු 4යි. ගැලපෙන toy එකක් තියෙනවද?", "රු. 7000ට අඩුවෙන් තියෙන toys ටිකක් එවන්නකෝ.",
                 "duwata awurudu 6 toy ekak thiyenawada"):
        assert chat.LOCAL_FACT.search(text), text
    assert not chat.LOCAL_FACT.search("මේක stock තියෙනවද?") and not chat.LOCAL_FACT.search("Price eka kiyada?")
    assert chat.language("Home delivery karanawada?") == "singlish"


def test_local_language_reason_is_built_from_facts_and_the_quote():
    """Round 11: a Singlish or Sinhala customer gets the listed facts and the original quote; nothing else."""
    from toyrec.explain import template
    f = {"title": "Bristle Blocks 60 Pcs", "category": "Building Toys", "age": "3-6 years", "price": "Rs 1,350", "rating": "3.9/5 from 156 ratings"}
    qs = [{"id": "R1", "text": "duwata aurudu 4 ekata gaththe, godak asai."}]
    for lang in ("singlish", "sinhala"):
        words = load("chat")["phrases"][lang]
        text = template.render_local(f, qs, words)
        for part in (f["title"], f["category"], "3-6", f["price"], f["rating"], qs[0]["text"], "[R1]"):
            assert part in text, (lang, part)
        assert "Rs" not in template.render_local({**f, "price": None}, [], words)          # no price listed: none stated
    assert load("chat")["local_reasons"] == {"singlish": "local_template", "sinhala": "local_template"}
