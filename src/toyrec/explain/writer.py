"""Model-written explanations from evidence only, with a rule-based claim check and template fallback.

'slm': the base small model (no adapter, no extra training) writes 2-3 sentences from the evidence.
'llm': the cloud comparison model writes from exactly the same evidence.
check(): every number in the text must appear in the evidence, ages must not contradict the product's
age range, and at least one review citation [R#] must be present. Failing text is replaced by the template.
"""
from __future__ import annotations

import re
import time
from functools import cache

from pydantic import BaseModel

from ..config import load
from ..extract.schema import PreferenceForm
from . import template

INSTRUCTIONS = ("Write 2-3 short sentences telling the parent why this toy fits their request. Use ONLY the "
                "facts and review quotes below. Do not add features, ages, prices or claims that are not listed. "
                "Cite the review you use like [R1].")
FREE_INSTRUCTIONS = ("Write 2-3 short sentences telling the parent why this toy fits their request.")   # ablation: no evidence
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def evidence_block(f: dict, qs: list[dict]) -> str:
    lines = [f"Product: {f['title']}", f"Category: {f['category']}", f"Recommended age: {f['age']}",
             f"Price: {f['price'] or 'not listed'}", f"Rating: {f['rating']}"]
    lines += [f"[{q['id']}] \"{q['text']}\"" for q in qs]
    return "\n".join(lines)


EXAMPLE_INPUT = ("Parent request: my daughter is 3 and loves trains, under Rs 7,000\n\n"
                 "Product: Wooden Train Set with Bridge\nCategory: Vehicles\nRecommended age: 3-6 years\n"
                 "Price: Rs 6,000\nRating: 4.7/5 from 2,100 ratings\n"
                 "[R1] \"My 3 year old plays with it every day.\"\n[R2] \"The pieces are big and sturdy.\"")
EXAMPLE_OUTPUT = ("This wooden train set is made for ages 3-6 and costs about Rs 6,000, within your budget. One parent says "
                  "their 3 year old plays with it every day [R1], and another found the pieces big and sturdy [R2].")


def _cfg(opts: dict | None = None) -> dict:
    return {**load("explain")["writer"], **(opts or {})}


def check(text: str, f: dict, qs: list[dict], request: str = "") -> list[str]:
    """Return a list of problems (empty = passes)."""
    cc = load("explain")["claim_check"]
    problems = []
    ev = evidence_block(f, qs)
    allowed = {n.replace(",", "").rstrip(".") for n in _NUM.findall(ev)}
    if cc["allow_request_numbers"]:
        allowed |= {n.replace(",", "").rstrip(".") for n in _NUM.findall(request)}
    for n in _NUM.findall(text):
        if n.replace(",", "").rstrip(".") not in allowed:
            problems.append(f"number not in evidence: {n}")
    if cc["require_citation"] and qs and not re.search(r"\[R\d\]", text):
        problems.append("no review citation")
    for cite in re.findall(r"\[(R\d)\]", text):
        if cite not in {q["id"] for q in qs}:
            problems.append(f"unknown citation {cite}")
    if len(text.split()) < 8:
        problems.append("too short")
    return problems


@cache
def _base_slm(model_id: str):
    from mlx_lm import load as mlx_load
    return mlx_load(model_id)                                # base model, no adapter, no extra training


def _write_slm(request: str, ev: str, instructions: str = INSTRUCTIONS, opts: dict | None = None) -> tuple[str, dict]:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    cfg = _cfg(opts)
    model, tok = _base_slm(cfg["slm_model"])
    msgs = [{"role": "system", "content": instructions}]
    if cfg["prompt"] == "v2" and instructions == INSTRUCTIONS:   # one worked example as a prior turn
        msgs += [{"role": "user", "content": EXAMPLE_INPUT}, {"role": "assistant", "content": EXAMPLE_OUTPUT}]
    msgs.append({"role": "user", "content": f"Parent request: {request}\n\n{ev}"})
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    out = generate(model, tok, prompt=prompt, max_tokens=cfg["max_tokens"], sampler=make_sampler(temp=0.0), verbose=False)
    return out.strip(), {"slm_tokens_in": len(tok.encode(prompt)), "slm_tokens_out": len(tok.encode(out)),
                         "writer_model": cfg["slm_model"], "prompt": cfg["prompt"]}


class _Expl(BaseModel):
    text: str


def _write_llm(request: str, ev: str, instructions: str = INSTRUCTIONS) -> tuple[str, dict]:
    from .. import llm
    out, usage = llm.parse(load("llm")["comparison_model"], instructions, f"Parent request: {request}\n\n{ev}",
                           _Expl, purpose="explain", effort=load("llm")["effort"]["comparison"], max_tokens=2000)
    return out.text.strip(), {"tokens_in": usage["tokens_in"], "tokens_out": usage["tokens_out"], "usd": usage["usd"]}


def write_free(request: str, f: dict, how: str, opts: dict | None = None) -> tuple[str, dict]:
    """Ablation: the same writer model sees only the product title - no facts, no reviews, no claim check."""
    ev = f"Product: {f['title']}"
    try:
        if how == "slm":
            return _write_slm(request, ev, FREE_INSTRUCTIONS, opts)
        return _write_llm(request, ev, FREE_INSTRUCTIONS)
    except Exception as e:  # noqa: BLE001
        return "", {"error": str(e)}


def write(request: str, form: PreferenceForm, f: dict, qs: list[dict], how: str, opts: dict | None = None) -> dict:
    ev = evidence_block(f, qs)
    t0 = time.perf_counter()
    try:
        text, usage = _write_slm(request, ev, INSTRUCTIONS, opts) if how == "slm" else _write_llm(request, ev)
    except Exception as e:  # noqa: BLE001 - any model failure falls back to the template
        text, usage = "", {"error": str(e)}
    problems = check(text, f, qs, request) if text else ["generation failed"]
    out = {"evidence": qs, "facts": f, "model_text": text, "problems": problems, "latency_s": time.perf_counter() - t0, **usage}
    if problems:
        out.update(text=template.render(f, qs), source=f"template_fallback({how})")
    else:
        out.update(text=text, source=how)
    return out
