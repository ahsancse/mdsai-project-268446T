"""Round 6 local-judge study: grades from any judge other than the Claude judge never reach the official eval/qrels/
caches. They go to the study's own cache (results/round_6/local_judge/), and the guard fires before any judge call."""
import json

import pytest

from toyrec import llm, local_llm
from toyrec.config import EVAL, RESULTS, ROOT
from toyrec.eval import grounding, judge
from toyrec.eval.grounding import Claim, Judged, JudgedBatch

QRELS = EVAL / "qrels"
FACTS = {"title": "Wooden Kite", "category": "Outdoor", "age": "6-12 years", "price": "Rs 2,000",
         "rating": "4.5/5 from 120 ratings"}
ITEM = {"text": "This kite suits ages 6-12 and one parent says it flies well [R1].", "facts": FACTS,
        "evidence": [{"id": "R1", "text": "It flies well on the beach."}]}


def never(*args, **kwargs):
    raise AssertionError("the judge must not be called")


def _state(path):
    """Size and modification time of a file (None if it does not exist), to show it was not touched."""
    return (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None


@pytest.mark.parametrize("path", [judge.JUDGMENTS, grounding.CACHE, QRELS / "local_judge.jsonl",
                                  QRELS / "audit" / "local.jsonl", str(judge.JUDGMENTS)],
                         ids=["judgments", "grounding", "new_file", "subdir", "str"])
@pytest.mark.parametrize("parse", [local_llm.parse, never], ids=["local_llm.parse", "fake"])
def test_guard_official_rejects_other_judges_on_eval_qrels(path, parse):
    with pytest.raises(ValueError, match="non-Claude judge"):
        judge.guard_official(path, parse)


def test_guard_official_resolves_relative_and_dotted_paths(monkeypatch):
    monkeypatch.chdir(ROOT)
    for path in ("eval/qrels/judgments.jsonl", RESULTS / "round_6" / "local_judge" / ".." / ".." / ".." / "eval" / "qrels"):
        with pytest.raises(ValueError, match="non-Claude judge"):
            judge.guard_official(path, local_llm.parse)


def test_guard_official_allows_the_study_cache_and_the_claude_judge(tmp_path):
    for path in (RESULTS / "round_6" / "local_judge" / "judgments.jsonl",
                 RESULTS / "round_6" / "local_judge" / "grounding_judgments.jsonl", tmp_path / "judgments.jsonl"):
        judge.guard_official(path, local_llm.parse)
        judge.guard_official(path, never)
    judge.guard_official(judge.JUDGMENTS, llm.parse)
    judge.guard_official(grounding.CACHE, llm.parse)


def test_grounding_judge_refuses_eval_qrels_before_any_call():
    before = _state(grounding.CACHE)
    for path in (grounding.CACHE, QRELS / "grounding_local.jsonl"):
        with pytest.raises(ValueError, match="non-Claude judge"):
            grounding.judge([ITEM], cache_path=path, parse=never, model="q35_4b")
    assert _state(grounding.CACHE) == before and not (QRELS / "grounding_local.jsonl").exists()


def test_judge_pool_refuses_eval_qrels_before_any_call():
    before = _state(judge.JUDGMENTS)
    for path in (None, judge.JUDGMENTS):                 # None = the default official cache
        with pytest.raises(ValueError, match="non-Claude judge"):
            judge.judge_pool([{"id": "t1", "text": "a kite for a 9 year old"}], {"run": {"t1": ["B000TEST01"]}},
                             path=path, parse=never, model="q35_4b")
    assert _state(judge.JUDGMENTS) == before


def test_grounding_judge_with_a_local_parse_writes_only_its_own_cache(tmp_path):
    path = tmp_path / "local_judge" / "grounding_judgments.jsonl"
    calls = []

    def fake_parse(model, system, user, schema, purpose, effort="low", max_tokens=4000):
        calls.append({"model": model, "system": system, "schema": schema, "purpose": purpose})
        return schema(items=[Judged(id=0, claims=[Claim(claim="It flies well.", label="supported")])]), {"usd": 0.0}

    before = _state(grounding.CACHE)
    out = grounding.judge([ITEM, ITEM], cache_path=path, parse=fake_parse, model="q35_4b")
    assert out == [[{"claim": "It flies well.", "label": "supported"}]] * 2     # identical texts judged once
    assert len(calls) == 1 and calls[0]["model"] == "q35_4b" and calls[0]["schema"] is JudgedBatch
    assert calls[0]["system"] == grounding.SYSTEM and calls[0]["purpose"] == "judge_grounding"   # same prompt as Claude
    recs = [json.loads(line) for line in path.open()]
    assert len(recs) == 1 and recs[0]["judge"] == "q35_4b" and recs[0]["prompt"] == grounding.PROMPT_VERSION
    assert grounding.judge([ITEM], cache_path=path, parse=never, model="q35_4b") == out[:1]   # served from its cache
    assert _state(grounding.CACHE) == before
