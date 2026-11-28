"""toyrec.llm.parse against a mocked Anthropic API (a real client on an httpx2 mock transport - no network).

Code review C28: the reply is constrained with output_config.format and validated only after the call is logged, so
a cut-off, refused or unparsable reply raises LLMFailure (never a pydantic ValidationError) and is still counted.
Code review C13: LLMFailure carries the billed usage, and the extractor / explainer fallbacks report it.
"""
import json

import anthropic
import httpx2
import pydantic
import pytest
from pydantic import BaseModel

from toyrec import llm
from toyrec.config import load as real_load
from toyrec.explain import writer
from toyrec.extract import llm as llm_extract
from toyrec.extract import rules
from toyrec.extract.schema import PreferenceForm

MODEL = real_load("llm")["comparison_model"]
THINKING = {"type": "thinking", "thinking": "", "signature": "sig"}
KIT = {"title": "Science Experiment Kit", "category": "STEM", "age": "8-14 years", "price": "Rs 6,600",
       "rating": "4.4/5 from 1,234 ratings"}
KQ = [{"id": "R1", "text": "My son loves the experiments."}]


class Note(BaseModel):
    text: str


def _text(s: str) -> dict:
    return {"type": "text", "text": s}


def _message(content: list, stop_reason: str = "end_turn", tokens_in: int = 1000, tokens_out: int = 50) -> dict:
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": MODEL, "content": content,
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out}}


@pytest.fixture
def api(monkeypatch, tmp_path):
    """llm.client() talks to a mock transport; set state['reply'] to (status, body) or an exception to raise."""
    state = {"requests": [], "reply": None}

    def handler(request):
        state["requests"].append(json.loads(request.content))
        if isinstance(state["reply"], Exception):
            raise state["reply"]
        status, body = state["reply"]
        return httpx2.Response(status, json=body)

    fake = anthropic.Anthropic(api_key="test-key", max_retries=0,
                               http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    monkeypatch.setattr(llm, "_client", fake)
    monkeypatch.setattr(llm, "COST_LOG", tmp_path / "llm_costs.jsonl")
    monkeypatch.setattr(llm, "_warned", False)
    return state


def _cost_log() -> list[dict]:
    return [json.loads(line) for line in llm.COST_LOG.open()] if llm.COST_LOG.exists() else []


def _llm_config(monkeypatch, **overrides):
    cfg = {**real_load("llm"), **overrides}
    monkeypatch.setattr(llm, "load", lambda name: cfg if name == "llm" else real_load(name))


def test_parse_sends_a_json_schema_format_and_returns_the_validated_object(api):
    reply = '{"child_age_years": 4, "budget_max_lkr": 5000, "interests": [" Cars ", "cars"], "product_type": null, "avoid": []}'
    api["reply"] = (200, _message([THINKING, _text(reply)]))
    form, usage = llm.parse(MODEL, "sys", "my 4yo loves cars, under 5k", PreferenceForm, purpose="extract",
                            effort="low", max_tokens=2000)
    assert isinstance(form, PreferenceForm) and form.child_age_years == 4 and form.interests == ["cars"]  # validators ran
    body = api["requests"][0]
    assert body["output_config"] == {"effort": "low", "format": {"type": "json_schema",
                                                                  "schema": anthropic.transform_schema(PreferenceForm)}}
    assert body["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert "output_format" not in body and body["model"] == MODEL and body["max_tokens"] == 2000
    assert usage["tokens_in"] == 1000 and usage["tokens_out"] == 50 and usage["stop_reason"] == "end_turn"
    assert usage["usd"] == pytest.approx(llm.cost_usd(MODEL, 1000, 50))
    assert _cost_log() == [usage]


@pytest.mark.parametrize("content, stop_reason, message", [
    ([_text('{"child_age_years": 4, "interests": ["ca')], "max_tokens", "max_tokens"),    # cut off mid-JSON
    ([THINKING], "max_tokens", "max_tokens"),                                              # thinking used the budget
    ([_text('{"child_age_years": 4, "interests": [')], "end_turn", "unparsable output"),   # invalid JSON
    ([_text('{"child_age_years": "four"}')], "end_turn", "unparsable output"),             # wrong type
    ([_text("Sorry, I can't help with that.")], "end_turn", "unparsable output"),         # not JSON at all
    ([_text('{"child_age_years": 4')], "refusal", "refusal"),                              # refusal after partial output
    ([], "refusal", "refusal"),
    ([THINKING], "end_turn", "no parsed output"),
])
def test_billed_failures_raise_llm_failure_with_usage_and_are_logged(api, content, stop_reason, message):
    api["reply"] = (200, _message(content, stop_reason, tokens_in=900, tokens_out=40))
    with pytest.raises(llm.LLMFailure, match=message) as exc:
        llm.parse(MODEL, "sys", "user", PreferenceForm, purpose="extract")
    usage = exc.value.usage
    assert usage["tokens_in"] == 900 and usage["tokens_out"] == 40 and usage["stop_reason"] == stop_reason
    assert usage["usd"] == pytest.approx(llm.cost_usd(MODEL, 900, 40)) and usage["usd"] > 0
    assert _cost_log() == [usage]                     # the billed call is logged before validation


def test_unparsable_output_is_an_llm_failure_not_a_validation_error(api):
    api["reply"] = (200, _message([_text('{"text": 5}')]))
    with pytest.raises(llm.LLMFailure) as exc:
        llm.parse(MODEL, "sys", "user", Note, purpose="explain")
    assert isinstance(exc.value.__cause__, pydantic.ValidationError)
    assert "at text" in str(exc.value)


@pytest.mark.parametrize("reply, message", [
    ((400, {"type": "error", "error": {"type": "invalid_request_error", "message": "bad request"}}), "API error 400"),
    ((429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}), "rate limited"),
    (httpx2.ConnectError("offline"), "network/timeout"),
])
def test_failures_without_a_response_have_no_usage_and_are_not_logged(api, reply, message):
    api["reply"] = reply
    with pytest.raises(llm.LLMFailure, match=message) as exc:
        llm.parse(MODEL, "sys", "user", Note, purpose="explain")
    assert exc.value.usage == {} and _cost_log() == []


def test_llm_failure_usage_defaults_to_empty():
    e = llm.LLMFailure("boom")
    assert str(e) == "boom" and e.usage == {} and isinstance(e, RuntimeError)
    assert llm.LLMFailure("boom", {"usd": 0.1}).usage == {"usd": 0.1}


def test_hard_cap_blocks_the_call(api, monkeypatch):
    llm.COST_LOG.write_text(json.dumps({"usd": 1.0}) + "\n")
    _llm_config(monkeypatch, hard_cap_usd=1.0)
    with pytest.raises(llm.BudgetExceeded):
        llm.parse(MODEL, "sys", "user", Note, purpose="explain")
    assert api["requests"] == []


def test_soft_warning_is_printed_once_and_calls_go_on(api, monkeypatch, capsys):
    llm.COST_LOG.write_text(json.dumps({"usd": 1.0}) + "\n")
    _llm_config(monkeypatch, warn_usd=0.5, hard_cap_usd=None)
    api["reply"] = (200, _message([_text('{"text": "ok"}')]))
    for _ in range(2):
        out, _usage = llm.parse(MODEL, "sys", "user", Note, purpose="explain")
        assert out == Note(text="ok")
    assert capsys.readouterr().out.count("has passed the $0.5 safeguard") == 1
    assert len(api["requests"]) == 2 and len(_cost_log()) == 3


def test_extractor_fallback_reports_the_billed_usage(api):
    text = "my 4 year old loves trains"
    api["reply"] = (200, _message([_text('{"child_age_years": 4, "inter')], "max_tokens", tokens_in=1200, tokens_out=2000))
    form, info = llm_extract.extract(text)
    assert form == rules.extract(text)
    assert info["fallback"] is True and "max_tokens" in info["error"]
    assert info["tokens_in"] == 1200 and info["tokens_out"] == 2000
    assert info["usd"] == pytest.approx(llm.cost_usd(MODEL, 1200, 2000)) and info["usd"] > 0
    assert info["usd"] == pytest.approx(sum(r["usd"] for r in _cost_log()))     # per-request cost matches the log


def test_extractor_falls_back_instead_of_crashing_on_unparsable_output(api):
    api["reply"] = (200, _message([_text('{"child_age_years": "four"}')]))
    form, info = llm_extract.extract("toy for a four year old")
    assert info["fallback"] is True and info["usd"] > 0


def test_extractor_fallback_without_a_response_reports_zero(api):
    api["reply"] = httpx2.ConnectError("offline")
    _form, info = llm_extract.extract("my 4 year old loves trains")
    assert info["fallback"] is True and "network" in info["error"]
    assert (info["tokens_in"], info["tokens_out"], info["usd"]) == (0, 0, 0.0)


def test_failed_llm_explanation_keeps_the_billed_usage(api):
    api["reply"] = (200, _message([_text('{"text": "This kit is gre')], "max_tokens", tokens_in=700, tokens_out=2000))
    out = writer.write("a science kit for my 9 year old", PreferenceForm(child_age_years=9), KIT, KQ, how="llm")
    assert out["source"] == "template_fallback(llm)" and out["problems"] == ["generation failed"]
    assert "max_tokens" in out["error"] and out["tokens_in"] == 700 and out["tokens_out"] == 2000
    assert out["usd"] == pytest.approx(llm.cost_usd(MODEL, 700, 2000))
    text, usage = writer.write_free("a science kit for my 9 year old", KIT, how="llm")
    assert text == "" and usage["usd"] == pytest.approx(llm.cost_usd(MODEL, 700, 2000))


def test_successful_llm_explanation_passes_through(api):
    reply = json.dumps({"text": "Your 9 year old can run real experiments, and one parent says their son loves them [R1]."})
    api["reply"] = (200, _message([_text(reply)], tokens_in=600, tokens_out=40))
    out = writer.write("a science kit for my 9 year old", PreferenceForm(child_age_years=9), KIT, KQ, how="llm")
    assert out["source"] == "llm" and out["problems"] == [] and out["tokens_in"] == 600
