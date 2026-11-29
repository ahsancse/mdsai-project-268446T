"""Routing guards (round 6, step 1): a misspelled reader or writer name must fail loudly. It used to give an empty
form (reader), reach the paid cloud writer (writer), or be scored as a template (explanation label)."""
import importlib.util
from pathlib import Path

import pytest

from toyrec.explain import writer
from toyrec.extract.schema import PreferenceForm
from toyrec.pipeline import System, extract

F = {"title": "Race Track Set", "category": "Vehicles", "age": "3-8 years", "price": "Rs 4,500",
     "rating": "4.6/5 from 1,200 ratings"}
Q = [{"id": "R1", "text": "My 4 year old plays with it every day."}]
REQUEST = "a race track for my 4 year old"


def _forbidden(*args, **kwargs):
    raise AssertionError("a model writer was called")


def test_unknown_extractor_raises():
    with pytest.raises(ValueError, match="unknown extractor 'slmm'"):
        extract(REQUEST, "slmm")


def test_none_extractor_still_gives_an_empty_form():
    assert extract(REQUEST, "none") == (PreferenceForm(), {})


@pytest.mark.parametrize("kw", [{"extractor": "slmm"}, {"retriever": "bm-25"}, {"explainer": "local"}])
def test_system_rejects_unknown_components(kw):
    with pytest.raises(ValueError, match="unknown"):
        System("bad", **kw)


def test_every_defined_system_is_valid():
    from toyrec.systems import SYSTEMS  # importing builds every System, which runs the validation
    assert SYSTEMS and all(isinstance(s, System) for s in SYSTEMS.values())


def test_unknown_writer_never_reaches_a_model_writer(monkeypatch):
    monkeypatch.setattr(writer, "_write_llm", _forbidden)
    monkeypatch.setattr(writer, "_write_slm", _forbidden)
    out = writer.write(REQUEST, PreferenceForm(), F, Q, how="local")
    assert out["source"] == "template_fallback(local)" and out["problems"] == ["generation failed"]
    assert "unknown writer 'local'" in out["error"] and "usd" not in out


def test_unknown_writer_in_the_no_evidence_ablation(monkeypatch):
    monkeypatch.setattr(writer, "_write_llm", _forbidden)
    monkeypatch.setattr(writer, "_write_slm", _forbidden)
    text, usage = writer.write_free(REQUEST, F, "local")
    assert text == "" and "unknown writer 'local'" in usage["error"]


def test_known_writers_are_routed_as_before(monkeypatch):
    calls = []
    monkeypatch.setattr(writer, "_write_slm", lambda request, ev, instructions, opts: calls.append(("slm", instructions))
                        or ("x", {}))
    monkeypatch.setattr(writer, "_write_llm", lambda request, ev, instructions=writer.INSTRUCTIONS:
                        calls.append(("llm", instructions)) or ("x", {}))
    writer._generate("slm", REQUEST, "ev", None)
    writer._generate("llm", REQUEST, "ev", None)
    writer._generate("slm", REQUEST, "ev", None, free=True)
    writer._generate("llm", REQUEST, "ev", None, free=True)
    assert calls == [("slm", writer.INSTRUCTIONS), ("llm", writer.INSTRUCTIONS),
                     ("slm", writer.FREE_INSTRUCTIONS), ("llm", writer.FREE_INSTRUCTIONS)]


def test_explanation_labels_are_explicit():
    spec = importlib.util.spec_from_file_location(
        "eval_explanations", Path(__file__).parents[1] / "scripts/evaluation/eval_explanations.py")
    ee = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ee)
    assert [ee.writer_of(s) for s in ("slm", "template_fallback(slm)", "llm", "template_fallback(llm)", "template")] == [
        "slm", "slm", "llm", "llm", "template"]
    with pytest.raises(ValueError, match="unknown explanation source"):
        ee.writer_of("template_fallback(local)")
