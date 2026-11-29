"""toyrec.local_llm against a fake local server: an httpx2 MockTransport and a fake server record in a temporary
servers dir (no server, no model, no network).

Round 6: the client sends JSON-schema constrained decoding to llama.cpp only, never names a model or adapter (a
request naming a model makes mlx_lm.server load or download it), checks the served identity before every request,
and turns every infrastructure failure into LocalFailure so callers fall back and record the error.
"""
import json

import httpx2
import pytest

from toyrec import local_llm
from toyrec.eval.judge import Grades
from toyrec.local_llm import LocalFailure

LLAMA = {"port": 8091, "api_key": "test-key", "runtime": "llama_cpp", "model_key": "q35_2b", "format": "gguf",
         "quant": "q4_k_m", "adapter": None, "repo": "org/Qwen3.5-2B-GGUF", "revision": "a" * 40,
         "file": "models/hf/q35_2b-gguf/Qwen3.5-2B-Q4_K_M.gguf", "sha256": "b" * 64, "adapter_sha256": None,
         "chat_template_kwargs": {"enable_thinking": False}, "runtime_version": "version: 1 (test)", "ctx": 2048,
         "device": "gpu", "pid": 4242}
MLX = {**LLAMA, "api_key": None, "runtime": "mlx", "format": "mlx", "quant": "4bit", "adapter": "extractor_lora_r6_q35_2b",
       "repo": "org/Qwen3.5-2B-MLX-4bit", "file": "models/hf/q35_2b-mlx", "sha256": None, "chat_template_kwargs": {}}
JUDGE = {**LLAMA, "port": 8093, "model_key": "q35_4b", "ctx": 8192, "file": "models/hf/q35_4b-gguf/Qwen3.5-4B-Q4_K_M.gguf"}
MSGS = [{"role": "system", "content": "Fill the toy preference form as JSON."},
        {"role": "user", "content": "a wooden kite for a 7 year old"}]
SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}
GGUF_OPTS = {"local_model": "q35_2b", "format": "gguf", "quant": "q4_k_m"}


def completion(content, finish="stop", tokens_in=120, tokens_out=30, reasoning=None, timings=None) -> dict:
    """An OpenAI-style chat completion as llama-server / mlx_lm.server return it."""
    msg = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    body = {"id": "chatcmpl-test", "object": "chat.completion",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out, "total_tokens": tokens_in + tokens_out}}
    if timings is not None:
        body["timings"] = timings
    return body


class FakeServer:
    """Writes server records into a temporary servers dir and answers requests through a MockTransport.
    `reply` is (status, body) - a dict is sent as JSON, a str as text - or an exception to raise."""

    def __init__(self, root):
        self.root, self.requests, self.reply = root, [], (200, completion('{"x": 1}'))
        self.transport = httpx2.MockTransport(self._handle)

    def record(self, rec: dict, role: str = "reader") -> None:
        (self.root / f"{role}.json").write_text(json.dumps(rec))

    def _handle(self, request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        status, body = self.reply
        return httpx2.Response(status, json=body) if isinstance(body, dict) else httpx2.Response(status, text=body)

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].content)

    def chat(self, role="reader", **kw):
        return local_llm.chat(MSGS, role=role, max_tokens=kw.pop("max_tokens", 160), transport=self.transport, **kw)


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr(local_llm, "servers_dir", lambda: tmp_path)
    monkeypatch.setattr(local_llm, "SERVED", {})
    return FakeServer(tmp_path)


# ------------------------------------------------------------------------------------------------ request body
def test_llama_cpp_gets_a_json_schema_only_when_one_is_given(server):
    server.record(LLAMA)
    server.chat()
    server.chat(schema=SCHEMA)
    free, constrained = server.body(0), server.body(1)
    assert "response_format" not in free
    assert constrained["response_format"] == {"type": "json_schema",
                                              "json_schema": {"name": "output", "schema": SCHEMA, "strict": True}}
    rc = local_llm.cfg()["request"]
    for body in (free, constrained):
        assert not {"model", "adapters", "draft_model"} & body.keys()        # the served model is fixed at start-up
        assert body["messages"] == MSGS and body["max_tokens"] == 160 and body["stream"] is False
        assert body["temperature"] == rc["temperature"] == 0 and body["seed"] == rc["seed"] == 42   # greedy, seed 42
        assert body["cache_prompt"] is True and body["chat_template_kwargs"] == {"enable_thinking": False}
    req = server.requests[0]
    assert str(req.url) == "http://127.0.0.1:8091/v1/chat/completions" and req.method == "POST"
    assert req.headers["authorization"] == "Bearer test-key"


def test_extra_chat_template_kwargs_are_merged_over_the_record(server):
    server.record({**LLAMA, "model_key": "nux2_2b", "chat_template_kwargs": {}})
    server.chat()
    assert "chat_template_kwargs" not in server.body()                       # nothing to send
    server.chat(extra_kwargs={"template": '{"child_age_years": "number"}'})  # NuExtract's template
    assert server.body()["chat_template_kwargs"] == {"template": '{"child_age_years": "number"}'}
    server.record(LLAMA)
    server.chat(extra_kwargs={"template": "t"})
    assert server.body()["chat_template_kwargs"] == {"enable_thinking": False, "template": "t"}


def test_mlx_never_gets_response_format_model_or_adapters(server):
    server.record(MLX)
    server.chat(schema=SCHEMA, expect=local_llm.expected_identity({**GGUF_OPTS, "format": "mlx", "quant": "4bit",
                                                                  "adapter": "extractor_lora_r6_q35_2b"}))
    body = server.body()
    assert not {"response_format", "model", "adapters", "draft_model"} & body.keys()
    assert body["messages"] == MSGS and body["temperature"] == 0 and body["seed"] == 42
    assert "authorization" not in server.requests[0].headers                 # mlx_lm.server has no API key


# ------------------------------------------------------------------------------------------------ usage
def test_usage_maps_llama_cpp_counts_and_timings(server):
    server.record(LLAMA)
    server.reply = (200, completion('{"x": 1}', finish="length", tokens_in=321, tokens_out=45, reasoning="abc",
                                    timings={"prompt_ms": 12.5, "predicted_per_second": 88.0, "predicted_ms": 511.4}))
    text, usage = server.chat()
    assert text == '{"x": 1}'
    assert usage["tokens_in"] == 321 and usage["tokens_out"] == 45 and usage["finish_reason"] == "length"
    assert usage["runtime"] == "llama_cpp" and usage["model_key"] == "q35_2b" and usage["reasoning_chars"] == 3
    assert usage["prompt_ms"] == 12.5 and usage["predicted_per_second"] == 88.0 and usage["latency_s"] >= 0
    served = local_llm.SERVED["reader"]                     # recorded in run_meta.json: identity only, no API key
    assert set(served) == set(local_llm.IDENTITY_KEYS) and served["model_key"] == "q35_2b"
    assert served["sha256"] == "b" * 64 and "api_key" not in served


def test_usage_without_timings_or_counts(server):
    server.record(MLX)
    server.reply = (200, {"choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "stop"}]})
    text, usage = server.chat()
    assert text == ""
    assert usage["tokens_in"] == 0 and usage["tokens_out"] == 0 and usage["reasoning_chars"] == 0
    assert usage["runtime"] == "mlx" and usage["finish_reason"] == "stop"
    assert "prompt_ms" not in usage and "predicted_per_second" not in usage


# ------------------------------------------------------------------------------------------------ failures
@pytest.mark.parametrize("reply, message", [
    ((500, "internal server error"), "HTTP 500"),
    ((503, "Loading model"), "HTTP 503"),
    (httpx2.ConnectError("connection refused"), "ConnectError"),
    (httpx2.ConnectTimeout("connect timed out"), "ConnectTimeout"),
    (httpx2.ReadTimeout("timed out"), "ReadTimeout"),
])
def test_infrastructure_failures_raise_local_failure(server, reply, message):
    server.record(LLAMA)
    server.reply = reply
    with pytest.raises(LocalFailure, match=message) as exc:
        server.chat()
    assert exc.value.usage["latency_s"] >= 0 and "tokens_in" not in exc.value.usage
    assert local_llm.SERVED == {}                          # a failed call is not recorded as a served identity


def test_abort_marker_blocks_every_request(server):
    server.record(LLAMA)
    (server.root / "ABORT").write_text("2026-01-01 10:00:00 reader_q35_2b: memory pressure level 4\n")
    with pytest.raises(LocalFailure, match="monitor abort: .*memory pressure level 4"):
        server.chat()
    (server.root / "ABORT").write_text("")                 # an empty marker still blocks
    with pytest.raises(LocalFailure, match="monitor abort"):
        server.chat()
    assert server.requests == []


def test_no_server_record_raises(server):
    with pytest.raises(LocalFailure, match="no local writer server is running"):
        server.chat(role="writer")
    assert server.requests == []


@pytest.mark.parametrize("expect", [
    {"model_key": "q35_4b"},                                                       # another model
    local_llm.expected_identity({**GGUF_OPTS, "format": "mlx", "quant": "4bit"}),  # another runtime
    local_llm.expected_identity({**GGUF_OPTS, "quant": "q8_0"}),                   # another quant
    local_llm.expected_identity({**GGUF_OPTS, "adapter": "extractor_lora_r6_q35_2b"}),
], ids=["model", "runtime", "quant", "adapter"])
def test_identity_mismatch_raises_before_any_request(server, expect):
    server.record(LLAMA)
    with pytest.raises(LocalFailure, match="was expected"):
        server.chat(expect=expect)
    assert server.requests == []
    server.chat(expect=local_llm.expected_identity(GGUF_OPTS))                     # the matching identity goes through
    assert len(server.requests) == 1


def test_expected_identity():
    assert local_llm.expected_identity(GGUF_OPTS) == {"model_key": "q35_2b", "runtime": "llama_cpp", "quant": "q4_k_m",
                                                      "adapter": None}
    lora = {"local_model": "q35_2b", "format": "mlx", "quant": "4bit", "adapter": "extractor_lora_r6_q35_2b"}
    assert local_llm.expected_identity(lora) == {"model_key": "q35_2b", "runtime": "mlx", "quant": "4bit",
                                                 "adapter": "extractor_lora_r6_q35_2b"}
    assert local_llm.expected_identity(lora).items() <= MLX.items()


@pytest.mark.parametrize("url", ["http://127.0.0.1:8091/v1/chat/completions", "http://localhost:8092/props",
                                 "http://[::1]:8093/v1/models"])
def test_check_loopback_accepts_loopback(url):
    local_llm.check_loopback(url)


@pytest.mark.parametrize("url", ["http://0.0.0.0:8091", "http://[::]:8091", "http://192.168.1.20:8091/v1",
                                 "http://10.0.0.5:8091", "http://example.com/v1", "http://127.0.0.1.example.com:8091",
                                 "http://127.0.0.1@example.com:8091", "http:///v1/chat/completions"])
def test_check_loopback_rejects_other_hosts(url):
    with pytest.raises(ValueError, match="loopback"):
        local_llm.check_loopback(url)


# ------------------------------------------------------------------------------------------------ health
def test_health_compares_the_loaded_file_with_the_record(server):
    server.record(LLAMA)
    server.reply = (200, {"model_path": "/abs/models/hf/q35_2b-gguf/Qwen3.5-2B-Q4_K_M.gguf"})
    assert local_llm.health("reader", transport=server.transport)["model_key"] == "q35_2b"
    req = server.requests[-1]
    assert req.method == "GET" and str(req.url) == "http://127.0.0.1:8091/props"
    server.reply = (200, {"model_path": "/abs/models/hf/q35_4b-gguf/Qwen3.5-4B-Q4_K_M.gguf"})
    with pytest.raises(LocalFailure, match="loaded Qwen3.5-4B-Q4_K_M.gguf"):
        local_llm.health("reader", transport=server.transport)
    server.reply = httpx2.ConnectError("connection refused")
    with pytest.raises(LocalFailure, match="not answering"):
        local_llm.health("reader", transport=server.transport)
    server.record(MLX)
    server.reply = (200, {"object": "list", "data": [{"id": "served"}]})
    local_llm.health("reader", transport=server.transport)
    assert str(server.requests[-1].url) == "http://127.0.0.1:8091/v1/models"


# ------------------------------------------------------------------------------------------------ parse (local judge)
def test_parse_validates_constrained_json_after_a_leaked_think_block(server):
    server.record(JUDGE, role="judge")
    reply = '<think>The schema wants {"grades": [...]}</think>\n```json\n{"grades": [{"id": "B01", "grade": 2}]}\n```'
    server.reply = (200, completion(reply, tokens_in=900, tokens_out=40))
    out, usage = local_llm.parse("q35_4b", "judge system", "judge user", Grades, purpose="judge_relevance",
                                 transport=server.transport)
    assert out == Grades(grades=[{"id": "B01", "grade": 2}])
    assert usage["purpose"] == "judge_relevance" and usage["usd"] == 0.0 and usage["tokens_in"] == 900
    body = server.body()
    assert body["messages"] == [{"role": "system", "content": "judge system"}, {"role": "user", "content": "judge user"}]
    assert body["response_format"]["json_schema"]["schema"] == Grades.model_json_schema()
    assert str(server.requests[0].url) == "http://127.0.0.1:8093/v1/chat/completions"


@pytest.mark.parametrize("reply", [
    '{"grades": [{"id": "B01", "grade": 5}]}',          # outside the schema (grades are 0, 1 or 2)
    '{"grades": [{"id": "B01", "gra',                   # cut off at max_tokens
    "I cannot grade these products.",                   # not JSON
    "<think>still thinking about {the grades}",         # an unterminated reasoning block
    "",
])
def test_parse_raises_local_failure_on_invalid_output(server, reply):
    server.record(JUDGE, role="judge")
    server.reply = (200, completion(reply, finish="length", tokens_in=900, tokens_out=4000))
    with pytest.raises(LocalFailure, match="invalid judge_relevance output") as exc:
        local_llm.parse("q35_4b", "sys", "user", Grades, purpose="judge_relevance", transport=server.transport)
    assert exc.value.usage["tokens_in"] == 900 and exc.value.usage["tokens_out"] == 4000   # measured usage is kept
    assert isinstance(exc.value.__cause__, ValueError)


def test_parse_checks_the_judge_model(server):
    server.record(JUDGE, role="judge")
    with pytest.raises(LocalFailure, match="model_key='q35_4b', but 'q35_9b' was expected"):
        local_llm.parse("q35_9b", "sys", "user", Grades, purpose="judge_relevance", transport=server.transport)
    assert server.requests == []


# ------------------------------------------------------------------------------------------------ text helpers
@pytest.mark.parametrize("text, expected", [
    ("<think>a plan</think>The answer.", "The answer."),
    ('<think>\n\n</think>\n\n{"a": 1}', '\n\n{"a": 1}'),
    ("No reasoning here.", "No reasoning here."),
    ("<think>unterminated", "<think>unterminated"),
])
def test_strip_thinking(text, expected):
    assert local_llm.strip_thinking(text) == expected


@pytest.mark.parametrize("text, expected", [
    ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ('Sure! {"a": {"b": 2}} Hope this helps.', '{"a": {"b": 2}}'),
    ('<think>draft {"a": 0}</think>{"a": 1}', '{"a": 1}'),
    ("no json here", "no json here"),
])
def test_json_part(text, expected):
    assert local_llm._json_part(text) == expected
