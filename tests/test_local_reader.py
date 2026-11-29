"""Local readers (round 6): slm.extract with backend "local" and a fake local_llm.chat (no server, no model).

A reply that is not a valid form falls back to the rule reader (fallback=True, no error); an infrastructure failure
falls back too and records the error; neither is ever cached. The extraction-cache id changes with every setting
that changes the reader's output, the in-process reader keeps its id, and the few-shot prompt rows are
leakage-tested against the evaluation requests.
"""
import json

import pytest

from toyrec import local_llm, pipeline
from toyrec.config import ROOT, load
from toyrec.eval import leakage
from toyrec.extract import cache, rules, slm
from toyrec.extract.llm import SYSTEM as GUIDE
from toyrec.extract.schema import AVOIDS, PRODUCT_TYPES, PreferenceForm, form_json_schema, parse_form

TEXT = "my 6 year old loves trains, under Rs 4000"
OPTS = {"backend": "local", "local_model": "q35_2b", "format": "gguf", "quant": "q4_k_m", "prompt": "finetuned",
        "constrained": True, "adapter": None}
GOOD = json.dumps({"child_age_years": 6, "budget_max_lkr": 4000, "interests": ["trains"], "product_type": "vehicles",
                   "avoid": []})
USAGE = {"tokens_in": 210, "tokens_out": 42, "latency_s": 0.4, "finish_reason": "stop", "runtime": "llama_cpp",
         "model_key": "q35_2b", "reasoning_chars": 0}
FEWSHOT = (("a kite for my 9 year old", json.dumps({"child_age_years": 9, "budget_max_lkr": None, "interests": ["kites"],
                                                     "product_type": "outdoor", "avoid": []})),
           ("wooden blocks, no paint", json.dumps({"child_age_years": None, "budget_max_lkr": None, "interests": ["blocks"],
                                                    "product_type": "building", "avoid": ["mess"]})))
TRAIN = ROOT / load("extractor")["train_data"] / "train.jsonl"
INVALID = ['{"child_age_years": 6, "interests": ["tra',                  # cut off at max_tokens
           '{"child_age_years": "six"}',                                 # wrong type
           '{"product_type": "spaceships"}',                             # outside the enumeration
           "I am not sure what this parent wants.",                      # not JSON
           ""]


@pytest.fixture
def reader(monkeypatch, tmp_path):
    """local_llm.chat replaced by a fake: state["reply"] is the text to return or a LocalFailure to raise, and
    state["usage"] the usage. The extraction cache goes to tmp_path, so no test can write results/cache, and the
    few-shot rows are fixed, so no test needs the training data."""
    state = {"calls": [], "reply": GOOD, "usage": dict(USAGE), "cache": tmp_path / "extractions.jsonl"}

    def fake_chat(messages, *, role, max_tokens, schema=None, expect=None, extra_kwargs=None, transport=None):
        state["calls"].append({"messages": messages, "role": role, "max_tokens": max_tokens, "schema": schema,
                               "expect": expect, "extra_kwargs": extra_kwargs})
        if isinstance(state["reply"], Exception):
            raise state["reply"]
        return state["reply"], dict(state["usage"])

    monkeypatch.setattr(local_llm, "chat", fake_chat)
    monkeypatch.setattr(slm, "_fewshot_rows", lambda: FEWSHOT)
    monkeypatch.setattr(cache, "PATH", state["cache"])
    monkeypatch.setattr(cache, "_mem", None)
    return state


def _cached(path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


# ------------------------------------------------------------------------------------------------ slm.extract
def test_valid_reply_gives_the_model_form(reader):
    form, info = slm.extract(TEXT, OPTS)
    assert form == PreferenceForm(child_age_years=6, budget_max_lkr=4000, interests=["trains"], product_type="vehicles")
    assert info["fallback"] is False and "error" not in info and info["backend"] == "local"
    assert info["local_model"] == "q35_2b" and info["finish_reason"] == "stop" and info["thinking_leak"] is False
    assert info["slm_tokens_in"] == 210 and info["slm_tokens_out"] == 42 and info["raw"] == GOOD
    call = reader["calls"][0]
    assert call["role"] == "reader" and call["max_tokens"] == load("extractor")["inference"]["max_tokens"]
    assert call["schema"] == form_json_schema() and call["expect"] == local_llm.expected_identity(OPTS)
    assert call["extra_kwargs"] is None and call["messages"] == slm.messages(TEXT, "finetuned")


def test_free_decoding_sends_no_schema(reader):
    slm.extract(TEXT, {**OPTS, "constrained": False})
    assert reader["calls"][0]["schema"] is None


def test_leaked_thinking_and_code_fences_are_read_and_flagged(reader):
    reader["reply"] = '<think>age 6, budget {4000}</think>\n```json\n' + GOOD + "\n```"
    form, info = slm.extract(TEXT, OPTS)
    assert form.interests == ["trains"] and info["fallback"] is False and info["thinking_leak"] is True
    reader["reply"], reader["usage"] = GOOD, {**USAGE, "reasoning_chars": 120}     # reasoning returned separately
    assert slm.extract(TEXT, OPTS)[1]["thinking_leak"] is True


@pytest.mark.parametrize("reply", INVALID)
def test_invalid_reply_falls_back_to_rules_without_an_error(reader, reply):
    reader["reply"] = reply
    form, info = slm.extract(TEXT, OPTS)
    assert form == rules.extract(TEXT)
    assert info["fallback"] is True and "error" not in info and info["backend"] == "local"


def test_local_failure_falls_back_to_rules_and_records_the_error(reader):
    reader["reply"] = local_llm.LocalFailure("reader server request failed (ConnectError: refused)", {"latency_s": 0.01})
    form, info = slm.extract(TEXT, OPTS)
    assert form == rules.extract(TEXT)
    assert info["fallback"] is True and "ConnectError" in info["error"] and info["backend"] == "local"
    assert info["slm_tokens_in"] == 0 and info["slm_tokens_out"] == 0 and info["raw"] == ""


def test_nuextract_prompt_sends_its_template(reader):
    slm.extract(TEXT, {**OPTS, "local_model": "nux2_2b", "prompt": "nuextract"})
    call = reader["calls"][0]
    assert call["messages"] == [{"role": "user", "content": TEXT}]
    assert call["extra_kwargs"] == {"template": json.dumps(slm.NUEXTRACT_TEMPLATE)}
    assert slm.NUEXTRACT_TEMPLATE["product_type"] == list(PRODUCT_TYPES)
    assert slm.NUEXTRACT_TEMPLATE["avoid"] == [list(AVOIDS)]


# ------------------------------------------------------------------------------------------------ pipeline + cache
def test_pipeline_caches_the_model_form_under_the_local_cache_id(reader):
    form, info = pipeline.extract(TEXT, "slm", use_cache=True, opts=OPTS)
    assert info["fallback"] is False
    recs = _cached(reader["cache"])
    assert len(recs) == 1 and recs[0]["extractor"] == "slm" and recs[0]["model"] == local_llm.cache_id(OPTS)
    assert "raw" not in recs[0]["info"]
    again, info2 = pipeline.extract(TEXT, "slm", use_cache=True, opts=OPTS)       # a hit: no second request
    assert again == form and info2["cached"] is True and len(reader["calls"]) == 1
    pipeline.extract(TEXT, "slm", use_cache=True, opts={**OPTS, "quant": "q8_0"})  # another quant never reuses it
    assert len(reader["calls"]) == 2


@pytest.mark.parametrize("reply", [INVALID[1], local_llm.LocalFailure("monitor abort: running on battery")],
                         ids=["invalid_output", "local_failure"])
def test_pipeline_never_caches_fallbacks_or_errors(reader, reply):
    reader["reply"] = reply
    for use_cache in (True, False):
        form, info = pipeline.extract(TEXT, "slm", use_cache=use_cache, opts=OPTS)
        assert info["fallback"] is True and form == rules.extract(TEXT)
    assert _cached(reader["cache"]) == []
    pipeline.extract(TEXT, "slm", use_cache=True, opts=OPTS)                     # so the next run asks the model again
    assert len(reader["calls"]) == 3


def test_pipeline_applies_the_guards_to_local_forms(reader):
    text = "$15 train set for a 6 year old, no batteries"
    reader["reply"] = json.dumps({"child_age_years": 6, "budget_max_lkr": 15, "interests": ["trains", "batteries"],
                                  "product_type": None, "avoid": []})
    form, info = pipeline.extract(text, "slm", use_cache=False, opts=OPTS)
    assert form.budget_max_lkr == rules.extract_budget(text) == 4500             # $15 read as Rs 15 -> the rule reading
    assert form.interests == ["trains"] and form.avoid == ["batteries"]          # a misplaced constraint -> avoid
    assert info["guarded"] == ["avoid", "budget_max_lkr", "interests"]


# ------------------------------------------------------------------------------------------------ cache ids
PINS = {"m1": {"gguf": {"repo": "org/M1-GGUF", "revision": "1" * 40, "local_dir": "models/hf/m1-gguf",
                        "files": {"q4_k_m": [{"name": "m1-Q4_K_M.gguf", "size": 1, "sha256": "a" * 64}],
                                  "q8_0": [{"name": "m1-Q8_0.gguf", "size": 2, "sha256": "b" * 64}]}},
               "mlx": {"repo": "org/M1-MLX", "revision": "2" * 40, "local_dir": "models/hf/m1-mlx", "files": {"all": []}}}}
BASE = {"backend": "local", "local_model": "m1", "format": "gguf", "quant": "q4_k_m", "prompt": "guide_v3_fs4",
        "constrained": True, "adapter": None}


def test_cache_id_changes_with_every_setting_that_changes_the_output(monkeypatch):
    pins = json.loads(json.dumps(PINS))
    monkeypatch.setattr(local_llm, "pins", lambda: pins)
    ids = {"base": local_llm.cache_id(BASE),
           "runtime": local_llm.cache_id({**BASE, "format": "mlx"}),
           "quant": local_llm.cache_id({**BASE, "quant": "q8_0"}),
           "prompt": local_llm.cache_id({**BASE, "prompt": "finetuned"}),
           "constrained": local_llm.cache_id({**BASE, "constrained": False}),
           "adapter": local_llm.cache_id({**BASE, "adapter": "extractor_lora_r6_m1"})}
    assert ids["base"].startswith("local:gguf:org/M1-GGUF@111111111111:q4_k_m+-:guide_v3_fs4:json:")
    assert ids["base"] == local_llm.cache_id(dict(reversed(BASE.items())))      # deterministic, key order irrelevant
    pins["m1"]["gguf"]["revision"] = "3" * 40                                    # a new upstream revision
    ids["revision"] = local_llm.cache_id(BASE)
    real = local_llm.cfg()                                                       # other few-shot rows
    monkeypatch.setattr(local_llm, "cfg", lambda: {**real, "reader_prompts": {**real["reader_prompts"],
                                                                               "guide_v3_fs4": {"fewshot_rows": [0, 1]}}})
    ids["fewshot_rows"] = local_llm.cache_id(BASE)
    assert len(set(ids.values())) == len(ids), ids
    assert all(i.startswith("local:") for i in ids.values())
    assert "@unpinned:" in local_llm.cache_id({**BASE, "local_model": "not_pinned"})


def test_in_process_reader_keeps_its_cache_id():
    expected = "mlx-community/Qwen2.5-0.5B-Instruct-4bit+extractor_lora_distil_v3"
    assert pipeline.model_id("slm") == pipeline.model_id("slm", {}) == pipeline.model_id("slm", None) == expected
    assert pipeline.model_id("slm", OPTS).startswith("local:gguf:")


# ------------------------------------------------------------------------------------------------ schema + prompts
def test_form_json_schema_matches_the_form_and_the_taxonomy():
    s = form_json_schema()
    assert s["properties"]["product_type"]["enum"] == [*PRODUCT_TYPES, None]
    assert s["properties"]["avoid"]["items"]["enum"] == list(AVOIDS)
    taxonomy = load("taxonomy")
    assert set(PRODUCT_TYPES) == set(taxonomy["product_types"]) and set(AVOIDS) == set(taxonomy["avoid_terms"])
    assert s["required"] == list(PreferenceForm.model_fields) == list(s["properties"])
    assert s["additionalProperties"] is False and s["properties"]["interests"]["maxItems"] == 4
    assert all(v in slm.SCHEMA_HINT for v in (*PRODUCT_TYPES, *AVOIDS))


def test_messages_for_each_prompt(monkeypatch):
    monkeypatch.setattr(slm, "_fewshot_rows", lambda: FEWSHOT)
    assert slm.messages(TEXT, "finetuned") == [{"role": "system", "content": slm.SYSTEM_PROMPT},
                                               {"role": "user", "content": TEXT}]
    fs = slm.messages(TEXT, "guide_v3_fs4")
    assert fs[0] == {"role": "system", "content": f"{GUIDE}\n\n{slm.SCHEMA_HINT}"}
    assert [m["role"] for m in fs[1:]] == ["user", "assistant"] * len(FEWSHOT) + ["user"]
    assert [m["content"] for m in fs[1:-1]] == [c for pair in FEWSHOT for c in pair]
    assert fs[-1] == {"role": "user", "content": TEXT}
    assert slm.messages(TEXT, "nuextract") == [{"role": "user", "content": TEXT}]
    with pytest.raises(ValueError, match="unknown reader prompt"):
        slm.messages(TEXT, "guide_v9")


def test_every_configured_prompt_and_reader_condition_is_known(monkeypatch):
    monkeypatch.setattr(slm, "_fewshot_rows", lambda: FEWSHOT)
    lm = load("local_models")
    for prompt in lm["reader_prompts"]:
        assert slm.messages(TEXT, prompt)[-1] == {"role": "user", "content": TEXT}
    for name, cond in lm["reader_conditions"].items():
        assert cond["prompt"] in lm["reader_prompts"], name
        assert cond["format"] in ("gguf", "mlx"), name
        assert not (cond["format"] == "mlx" and cond["constrained"]), f"{name}: mlx_lm.server has no constrained decoding"


def test_label_guide_is_leak_free():
    assert leakage.leaks(GUIDE, 3) == set() and leakage.leaks(GUIDE, 4) == set()


@pytest.mark.skipif(not TRAIN.exists(), reason=f"needs {TRAIN.relative_to(ROOT)}")
def test_fewshot_rows_are_leak_free_training_rows():
    ids = load("local_models")["reader_prompts"]["guide_v3_fs4"]["fewshot_rows"]
    rows = slm._fewshot_rows()
    assert len(rows) == len(ids) == len(set(ids)) > 0
    for request, form_json in rows:
        for n in (3, 4):
            assert leakage.leaks(request, n) == set(), request
            assert leakage.leaks(form_json, n) == set(), form_json
        assert parse_form(form_json) is not None
    dev = ROOT / load("local_models")["round6"]["dev"]["reader_rows"]
    if dev.exists():                                    # a few-shot example is never scored on the dev rows
        dev_requests = {json.loads(line)["messages"][1]["content"] for line in dev.open()}
        assert not dev_requests & {request for request, _ in rows}
