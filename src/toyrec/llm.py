"""Thin wrapper around the Claude API: structured output, cost logging, soft spend warning, optional hard cap.

The cloud model is used only for the large-model comparison system and as the evaluation judge.
Every call is appended to results/llm_costs.jsonl with tokens, latency and USD cost.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import anthropic
from pydantic import BaseModel

from .config import RESULTS, load

COST_LOG = RESULTS / "llm_costs.jsonl"


class BudgetExceeded(RuntimeError):
    """Raised only when configs/llm.yaml sets hard_cap_usd and spend has reached it."""


class LLMFailure(RuntimeError):
    """Refusal, timeout, or unparsable output - callers fall back to the non-LLM path."""


_client: anthropic.Anthropic | None = None
_warned = False


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        cfg = load("llm")
        _client = anthropic.Anthropic(timeout=cfg["timeout_seconds"], max_retries=cfg["max_retries"])
    return _client


def spent_usd(log: Path = COST_LOG) -> float:
    if not log.exists():
        return 0.0
    return sum(json.loads(line)["usd"] for line in log.open())


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    pin, pout = load("llm")["price_per_mtok"][model]
    return (tokens_in * pin + tokens_out * pout) / 1e6


def parse(model: str, system: str, user: str, schema: type[BaseModel], purpose: str,
          effort: str = "low", max_tokens: int = 4000) -> tuple[BaseModel, dict]:
    """One structured-output call. Returns (parsed object, usage dict). Raises LLMFailure / BudgetExceeded."""
    global _warned
    cfg = load("llm")
    spent = spent_usd()
    if cfg.get("hard_cap_usd") is not None and spent >= cfg["hard_cap_usd"]:
        raise BudgetExceeded(f"LLM hard cap of ${cfg['hard_cap_usd']} reached")
    if not _warned and cfg.get("warn_usd") is not None and spent >= cfg["warn_usd"]:
        print(f"[llm] note: cumulative LLM spend ${spent:.2f} has passed the ${cfg['warn_usd']} safeguard (no hard cap)")
        _warned = True
    t0 = time.perf_counter()
    try:
        resp = client().messages.parse(
            model=model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort}, output_format=schema,
        )
    except (anthropic.APITimeoutError, anthropic.APIConnectionError) as e:
        raise LLMFailure(f"network/timeout: {e}") from e
    except anthropic.RateLimitError as e:
        raise LLMFailure(f"rate limited: {e}") from e
    except anthropic.APIStatusError as e:
        raise LLMFailure(f"API error {e.status_code}: {e.message}") from e
    latency = time.perf_counter() - t0
    u = resp.usage
    usage = {"model": model, "purpose": purpose, "tokens_in": u.input_tokens, "tokens_out": u.output_tokens,
             "latency_s": round(latency, 3), "usd": cost_usd(model, u.input_tokens, u.output_tokens),
             "stop_reason": resp.stop_reason, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    COST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with COST_LOG.open("a") as f:
        f.write(json.dumps(usage) + "\n")
    if resp.stop_reason == "refusal":
        raise LLMFailure("refusal")
    if resp.parsed_output is None:
        raise LLMFailure(f"no parsed output (stop_reason={resp.stop_reason})")
    return resp.parsed_output, usage
