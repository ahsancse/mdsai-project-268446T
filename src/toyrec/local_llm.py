"""Client for local OpenAI-compatible model servers (round 6): llama.cpp's `llama-server` and `mlx_lm.server`.

- Loopback only, one request at a time, no retries.
- JSON-schema constrained decoding is sent to llama.cpp only (mlx_lm.server has none; its output is validated after).
- Never sends `model`, `adapters` or `draft_model` to mlx_lm.server: a request naming a model makes it load (or
  download) that model. The served model is fixed when scripts/local/serve.py starts the server.
- Infrastructure failures (no server, monitor abort, served model differs from the one asked for, connection error,
  timeout, HTTP error) raise LocalFailure(msg, usage); callers fall back to rules / template and record the error.
  Model behaviour (truncated or invalid output) is returned to the caller, which validates it.

serve.py writes logs/local_servers/<role>.json: {"port", "api_key", "runtime", "model_key", "format", "quant",
"adapter", "repo", "revision", "file", "sha256", "chat_template_kwargs", "runtime_version", "ctx", "device", "pid"}.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlparse

from .config import ROOT, load

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
IDENTITY_KEYS = ("model_key", "runtime", "format", "quant", "adapter", "repo", "revision", "file", "sha256",
                 "adapter_sha256", "chat_template_kwargs", "runtime_version", "ctx", "device")
SERVED: dict[str, dict] = {}         # identity of every server used in this process, recorded in run_meta.json


class LocalFailure(RuntimeError):
    """An infrastructure failure of a local model server; `usage` keeps whatever was measured."""

    def __init__(self, msg: str, usage: dict | None = None):
        super().__init__(msg)
        self.usage = usage or {}


def cfg() -> dict:
    return load("local_models")


def pins() -> dict:
    """Pinned model files (configs/local_model_pins.yaml, written by scripts/local/fetch_models.py --resolve)."""
    return load("local_model_pins").get("models", {}) if (ROOT / "configs" / "local_model_pins.yaml").exists() else {}


def servers_dir() -> Path:
    return ROOT / cfg()["servers_dir"]


def abort_reason() -> str | None:
    """Set by the resource monitor; while it exists no request is sent."""
    p = servers_dir() / "ABORT"
    if not p.exists():
        return None
    return p.read_text().strip() or "monitor abort"


def server_info(role: str) -> dict:
    p = servers_dir() / f"{role}.json"
    if not p.exists():
        raise LocalFailure(f"no local {role} server is running (start it with scripts/local/serve.py)")
    return json.loads(p.read_text())


def check_loopback(url: str) -> None:
    host = urlparse(url).hostname
    if host not in LOOPBACK:
        raise ValueError(f"local model servers must listen on loopback, got {host!r}")


def runtime_of(fmt: str) -> str:
    return {"gguf": "llama_cpp", "mlx": "mlx"}[fmt]


def expected_identity(opts: dict) -> dict:
    """What the server for these system options must be serving (checked on every request)."""
    exp = {"model_key": opts["local_model"], "runtime": runtime_of(opts.get("format", "gguf"))}
    if opts.get("quant"):
        exp["quant"] = opts["quant"]
    exp["adapter"] = opts.get("adapter")
    return exp


def strip_thinking(text: str) -> str:
    """Drop a leaked reasoning block (<think>...</think>), which some chat templates emit even when thinking is off."""
    return text.split("</think>", 1)[1] if "</think>" in text else text


def _json_part(text: str) -> str:
    """The JSON object in a reply (drops a leaked <think> block, code fences or prose around it)."""
    text = strip_thinking(text)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text


def chat(messages: list[dict], *, role: str, max_tokens: int, schema: dict | None = None,
         expect: dict | None = None, extra_kwargs: dict | None = None, timeout_s: float | None = None,
         transport=None) -> tuple[str, dict]:
    """One greedy chat completion from the local server serving `role`. Returns (text, usage).

    usage: tokens_in, tokens_out, latency_s, finish_reason, runtime, model_key, reasoning_chars
    (+ prompt_ms, predicted_per_second from llama.cpp timings)."""
    import httpx2
    if (why := abort_reason()):
        raise LocalFailure(f"monitor abort: {why}")
    info = server_info(role)
    for k, v in (expect or {}).items():
        if info.get(k) != v:
            raise LocalFailure(f"the {role} server serves {k}={info.get(k)!r}, but {v!r} was expected")
    url = f"http://127.0.0.1:{info['port']}/v1/chat/completions"
    check_loopback(url)
    rc, role_cfg = cfg()["request"], cfg()["roles"][role]
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": rc["temperature"], "seed": rc["seed"],
            "stream": False}
    if info["runtime"] == "llama_cpp":
        body["cache_prompt"] = rc.get("cache_prompt", True)
        kwargs = {**(info.get("chat_template_kwargs") or {}), **(extra_kwargs or {})}
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema, "strict": True}}
    headers = {"Authorization": f"Bearer {info['api_key']}"} if info.get("api_key") else {}
    t0 = time.perf_counter()
    try:
        with httpx2.Client(timeout=httpx2.Timeout(timeout_s or role_cfg["timeout_s"], connect=rc["connect_timeout_s"]),
                           transport=transport) as client:
            r = client.post(url, json=body, headers=headers)
    except httpx2.HTTPError as e:
        raise LocalFailure(f"{role} server request failed ({e.__class__.__name__}: {e})",
                           {"latency_s": time.perf_counter() - t0}) from e
    latency = time.perf_counter() - t0
    if r.status_code != 200:
        raise LocalFailure(f"{role} server returned HTTP {r.status_code}: {r.text[:200]}", {"latency_s": latency})
    try:
        data = r.json()
    except ValueError as e:                                  # a non-JSON reply is an infrastructure failure too
        raise LocalFailure(f"{role} server returned non-JSON: {r.text[:200]}", {"latency_s": latency}) from e
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage_in = data.get("usage") or {}
    usage = {"tokens_in": int(usage_in.get("prompt_tokens", 0)), "tokens_out": int(usage_in.get("completion_tokens", 0)),
             "latency_s": latency, "finish_reason": choice.get("finish_reason"), "runtime": info["runtime"],
             "model_key": info.get("model_key"), "reasoning_chars": len(msg.get("reasoning_content") or "")}
    if timings := data.get("timings"):                       # llama.cpp only
        usage["prompt_ms"] = timings.get("prompt_ms")
        usage["predicted_per_second"] = timings.get("predicted_per_second")
    SERVED.setdefault(role, {k: info.get(k) for k in IDENTITY_KEYS})
    return msg.get("content") or "", usage


def parse(model: str | None, system: str, user: str, schema, purpose: str, effort: str = "low", max_tokens: int = 4000,
          role: str = "judge", transport=None):
    """Same call shape as toyrec.llm.parse, for the local-judge study: constrained JSON (llama.cpp) validated with
    pydantic. Invalid output raises LocalFailure so the item counts as unjudged."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text, usage = chat(msgs, role=role, max_tokens=max_tokens, schema=schema.model_json_schema(),
                       expect={"model_key": model} if model else None, transport=transport)
    try:
        out = schema.model_validate_json(_json_part(text))
    except ValueError as e:
        raise LocalFailure(f"invalid {purpose} output: {str(e)[:200]}", usage) from e
    return out, {**usage, "purpose": purpose, "usd": 0.0}


def health(role: str, transport=None) -> dict:
    """Ask the running server who it is (llama.cpp /props, mlx /v1/models) and compare with its record."""
    import httpx2
    info = server_info(role)
    base = f"http://127.0.0.1:{info['port']}"
    check_loopback(base)
    path = "/props" if info["runtime"] == "llama_cpp" else "/v1/models"
    headers = {"Authorization": f"Bearer {info['api_key']}"} if info.get("api_key") else {}
    try:
        with httpx2.Client(timeout=httpx2.Timeout(10, connect=cfg()["request"]["connect_timeout_s"]),
                           transport=transport) as client:
            r = client.get(base + path, headers=headers)
    except httpx2.HTTPError as e:
        raise LocalFailure(f"{role} server is not answering ({e.__class__.__name__})") from e
    if r.status_code != 200:
        raise LocalFailure(f"{role} server health check returned HTTP {r.status_code}")
    try:
        data = r.json()
    except ValueError as e:
        raise LocalFailure(f"{role} server health check returned non-JSON") from e
    if info["runtime"] == "llama_cpp":
        served = Path(str(data.get("model_path", ""))).name
        if info.get("file") and served and served != Path(info["file"]).name:
            raise LocalFailure(f"{role} server loaded {served}, but its record says {info['file']}")
    return {"runtime": info["runtime"], "model_key": info.get("model_key"), "response": data}


def warm(role: str, transport=None) -> None:
    """One generic request (not an evaluation text) so model load and prompt-cache setup are not timed."""
    health(role, transport=transport)
    chat([{"role": "user", "content": "A toy for a 5 year old."}], role=role, max_tokens=8, transport=transport)


def cache_id(opts: dict) -> str:
    """Extraction-cache identity for a local reader: runtime, pinned repo@revision, file or quant, adapter, prompt,
    constrained decoding, plus a hash of every resolved setting, so a changed model never reuses stale forms."""
    m = pins().get(opts["local_model"], {})
    fmt = opts.get("format", "gguf")
    pin = m.get(fmt, {})
    rev = (pin.get("revision") or "unpinned")[:12]
    constrained = "json" if (opts.get("constrained") and fmt == "gguf") else "free"
    from .extract import slm  # lazy: slm imports this module inside its functions
    from .extract.llm import PROMPT_VERSION
    prompt = opts.get("prompt", "finetuned")
    settings = {"opts": opts, "pin": pin, "prompt_cfg": cfg()["reader_prompts"].get(prompt, {}),
                # the full prompt text (label guide, schema hint, few-shot rows) and everything else that shapes the
                # output, so editing any of them can never reuse stale forms (CLAUDE.md: PROMPT_VERSION is in the key)
                "messages": slm.messages("", prompt), "label_guide": PROMPT_VERSION,
                "max_tokens": load("extractor")["inference"]["max_tokens"],
                "chat_template_kwargs": cfg()["candidates"].get(opts["local_model"], {}).get("chat_template_kwargs"),
                "nuextract_template": slm.NUEXTRACT_TEMPLATE if prompt == "nuextract" else None}
    h = hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return (f"local:{fmt}:{pin.get('repo', opts['local_model'])}@{rev}:{opts.get('quant', '-')}"
            f"+{opts.get('adapter') or '-'}:{opts.get('prompt')}:{constrained}:{h}")
