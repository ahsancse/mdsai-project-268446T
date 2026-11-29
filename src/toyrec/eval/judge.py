"""Pooled relevance judging with Claude as the judge (graded 0/1/2), cached in eval/qrels/judgments.jsonl.

TREC-style pooling: the top-10 of every system run are judged once and reused across rounds, so later
systems are scored on the same labels. Unjudged products count as not relevant.
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel

from .. import llm
from ..catalog import products, usd_to_lkr
from ..config import EVAL, load

JUDGMENTS = EVAL / "qrels" / "judgments.jsonl"
PROMPT_VERSION = "v1"

SYSTEM = """You are judging search results for a Sri Lankan online toy store. A parent wrote a request; for each
candidate product decide how well it fits.
2 = good fit: suitable for the child's age, within the stated budget (unknown price is acceptable), matches what
    the parent asked for, and breaks none of the stated constraints.
1 = partial fit: a reasonable suggestion a shop assistant might offer, but weaker on the main interest or type.
0 = not a fit: wrong age range, clearly over budget, breaks a stated constraint, or unrelated to the request.
Judge only from the product facts given. Prices are shown in LKR (converted from USD)."""


class Grade(BaseModel):
    id: str
    grade: Literal[0, 1, 2]


class Grades(BaseModel):
    grades: list[Grade]


def product_card(row) -> str:
    age = f"{row.age_min_years:g}+" if row.age_max_years != row.age_max_years else f"{row.age_min_years:g}-{row.age_max_years:g}"
    lkr = usd_to_lkr(row.price)
    price = "unknown" if lkr is None else f"Rs {lkr:,.0f}"
    desc = (row.features_text or row.description_text or "")[:350].replace("\n", " ")
    return f"[{row.parent_asin}] {row.title} | category: {row.subcategory} / {row.leaf_category} | age: {age} years | price: {price} | {desc}"


def text_sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def guard_official(path, parse) -> None:
    """Round 6: grades from any judge other than the Claude judge must never be written into the official
    eval/qrels/ caches (they are kept under results/round_6/local_judge/)."""
    from pathlib import Path
    if parse is not llm.parse and Path(path).resolve().is_relative_to((EVAL / "qrels").resolve()):
        raise ValueError(f"a non-Claude judge may not write to the official cache {path}")


def load_judgments(requests: list[dict] | None = None, path=None) -> dict[str, dict[str, int]]:
    """Grades by qid -> asin. With `requests`, a grade only counts if it was given for the request's current text
    (code review S2: grades are tied to the exact wording). `path`: another cache (round-6 local-judge study)."""
    path = path or JUDGMENTS
    current = {r["id"]: text_sha(r["text"]) for r in requests} if requests else None
    q: dict[str, dict[str, int]] = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            if current is not None and r.get("text_sha") != current.get(r["qid"]):
                continue
            q.setdefault(r["qid"], {})[r["asin"]] = r["grade"]
    return q


def judge_pool(requests: list[dict], runs: dict[str, dict[str, list[str]]], depth: int = 10, batch: int = 15, *,
               path=None, parse=None, model=None) -> int:
    """Judge every (query, product) in the top-`depth` of any run that is not judged yet. Returns #new judgments.
    `path`/`parse`/`model` let the round-6 local-judge study use a local model and its own cache; the prompt, the
    product cards and the schema stay identical."""
    path, parse = path or JUDGMENTS, parse or llm.parse
    guard_official(path, parse)
    done = load_judgments(requests, path)
    p = products().set_index("parent_asin", drop=False)
    model = model or load("llm")["judge_model"]
    new = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    for req in requests:
        qid = req["id"]
        pool = []
        for run in runs.values():
            for asin in run.get(qid, [])[:depth]:
                if asin not in done.get(qid, {}) and asin not in pool:
                    pool.append(asin)
        for i in range(0, len(pool), batch):
            chunk = pool[i:i + batch]
            cards = "\n".join(product_card(p.loc[a]) for a in chunk)
            user = f"Parent request: \"{req['text']}\"\n\nCandidates:\n{cards}\n\nReturn a grade for every candidate id."
            out, _ = parse(model, SYSTEM, user, Grades, purpose="judge_relevance",
                           effort=load("llm")["effort"]["judge"], max_tokens=4000)
            got = {g.id.strip("[]"): g.grade for g in out.grades}
            with path.open("a") as f:
                for a in chunk:
                    if a in got:
                        f.write(json.dumps({"qid": qid, "asin": a, "grade": got[a], "judge": model,
                                            "prompt": PROMPT_VERSION, "text_sha": text_sha(req["text"])}) + "\n")
                        done.setdefault(qid, {})[a] = got[a]
                        new += 1
    return new
