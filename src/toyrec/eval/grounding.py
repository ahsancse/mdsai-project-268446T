"""Unsupported-claim rate: an LLM judge splits each explanation into factual claims and checks each one
against exactly the evidence the writer was given (product facts + review quotes).

Results are cached in eval/qrels/grounding_judgments.jsonl keyed by a hash of (text, evidence).
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel

from .. import llm
from ..config import EVAL, load
from ..explain.writer import evidence_block

CACHE = EVAL / "qrels" / "grounding_judgments.jsonl"
PROMPT_VERSION = "v1"

SYSTEM = """You check product explanations written for parents. For each explanation you get the EVIDENCE the
writer was allowed to use and the EXPLANATION text. Split the explanation into atomic factual claims about the
product (features, age suitability, price, rating, what reviewers said, safety, materials). Ignore pure opinions
about the parent's request ("a great choice for your son") unless they assert a product fact.
Label each claim:
- supported: stated in or directly implied by the evidence;
- unsupported: not in the evidence, goes beyond it, or contradicts it (e.g. an age, feature or price not given)."""


class Claim(BaseModel):
    claim: str
    label: Literal["supported", "unsupported"]


class Judged(BaseModel):
    id: int
    claims: list[Claim]


class JudgedBatch(BaseModel):
    items: list[Judged]


def _key(text: str, ev: str) -> str:
    return hashlib.sha1(f"{PROMPT_VERSION}\n{text}\n{ev}".encode()).hexdigest()


def _load(path=None) -> dict[str, list[dict]]:
    path = path or CACHE
    out = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            out.setdefault(r["key"], r["claims"])   # first judgment wins: parallel shards may have judged a text twice
    return out


def judge(items: list[dict], batch: int = 6, *, cache_path=None, parse=None, model=None) -> list[list[dict] | None]:
    """items: [{"text", "facts", "evidence"}] -> list of claim lists (same order); None where the judge returned
    nothing for an item, so skipped items are never scored as perfectly grounded (code review S1).
    `cache_path`/`parse`/`model`: round-6 local-judge study (same prompt and schema, separate cache)."""
    from .judge import guard_official
    cache_path, parse = cache_path or CACHE, parse or llm.parse
    guard_official(cache_path, parse)
    cache = _load(cache_path)
    keyed = [(_key(it["text"], evidence_block(it["facts"], it["evidence"])), it) for it in items]
    todo = [(k, it) for k, it in keyed if k not in cache]
    todo = list({k: (k, it) for k, it in todo}.values())          # dedupe identical texts
    model = model or load("llm")["judge_model"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        listing = "\n\n".join(f"### id {j}\nEVIDENCE:\n{evidence_block(it['facts'], it['evidence'])}\nEXPLANATION:\n{it['text']}"
                              for j, (_, it) in enumerate(chunk))
        out, _ = parse(model, SYSTEM, listing + "\n\nReturn the claims for every id.", JudgedBatch,
                       purpose="judge_grounding", effort=load("llm")["effort"]["judge"], max_tokens=8000)
        got = {x.id: [c.model_dump() for c in x.claims] for x in out.items}
        with cache_path.open("a") as f:
            for j, (k, _) in enumerate(chunk):
                if j in got:
                    cache[k] = got[j]
                    f.write(json.dumps({"key": k, "claims": got[j], "judge": model, "prompt": PROMPT_VERSION}) + "\n")
    return [cache.get(k) for k, _ in keyed]


def rates(claims: list[dict] | None) -> dict:
    """Per-explanation rates. Unjudged -> judged=False and NaN rates; zero claims -> unsupported_rate NaN (undefined)
    but any_unsupported 0. Aggregate with nan-aware means and report the zero-claim count separately."""
    nan = float("nan")
    if claims is None:
        return {"judged": False, "n_claims": nan, "n_unsupported": nan, "unsupported_rate": nan, "any_unsupported": nan}
    n = len(claims)
    bad = sum(c["label"] == "unsupported" for c in claims)
    return {"judged": True, "n_claims": n, "n_unsupported": bad, "unsupported_rate": bad / n if n else nan,
            "any_unsupported": float(bad > 0)}
