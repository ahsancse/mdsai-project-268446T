"""Model-written explanations from evidence only, with a rule-based claim check and template fallback.

'slm': the base small model (no adapter, no extra training) writes 2-3 sentences from the evidence.
'llm': the cloud comparison model writes from exactly the same evidence.
check(): every number in the text must appear in the evidence or be the parent's age or budget from the form, a
stated price must be the listed price, ages stated for the product must lie in its recommended age range, and at
least one review citation ([R1] or [R1, R2]) must be present. Failing text is replaced by the template.
"""
from __future__ import annotations

import math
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

# Claim check. Citation labels and the rating scale carry digits that are not claims, so they are removed first.
_CITE = re.compile(r"\[\s*(R\d+(?:\s*(?:[,;&]|and)\s*R\d+)*)\s*\]")                    # [R1], [R1, R2]
_SCALE = re.compile(r"(?<=\d)(?:\s*stars?)?\s*(?:/|out\s+of)\s*5(?:\.0)?\b", re.I)     # 4.4/5, 4.4 out of 5
_THOUSANDS = re.compile(r"\b(\d+(?:\.\d+)?)k\b", re.I)                                  # 5k = 5000
# Money amounts: "Rs 6,600", "6,600 rupees", "costs about 6,600".
_MONEY = re.compile(r"\b(?:Rs|LKR)\.?\s*(\d[\d,]*(?:\.\d+)?)"
                    r"|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees|LKR)\b"
                    r"|\b(?:costs?|costing|priced\s+at|price\s+(?:is|of))\s+"
                    r"(?:(?:about|around|roughly|approximately|only|just|under|below|less\s+than)\s+)?"
                    r"(\d[\d,]*(?:\.\d+)?)", re.I)
_CLAUSE_BREAK = re.compile(r"[;!?]|[.,](?!\d)|\s[-–—]\s")
_COMPARE = re.compile(r"\b(?:under|below|within|less\s+than|up\s+to|no\s+more\s+than|not\s+more\s+than|at\s+most|"
                      r"cheaper\s+than|lower\s+than)\s+(?:(?:your|the|a)\s+)?(?:budget\s+(?:of\s+)?)?$", re.I)
_PRICE_WORD = re.compile(r"\b(budget|limit|costs?|costing|price[sd]?|pay|paid|sells?|sold|retails?)\b", re.I)
_BUDGET_AFTER = re.compile(r"\s*(?:budget|limit)\b", re.I)
# Ages stated for the product: "ages 3-5", "aged 6", "3-5 years", "3+ years", "4 and up", "2 year olds". A child's
# age ("their 3 year old [R1]", "your 7 year old") is not a claim about the product and is not matched.
_N = r"\d+(?:\.\d+)?"
_U = r"\s*-?\s*(?:months?|mos?|mths?|m|years?|yrs?|y)\b"                       # 18 months, 18m, 3 yrs, 3y
_TO = r"\s*(?:-|–|—|to)\s*"
_AGE_CLAIM = re.compile(rf"\b(?:ages?|aged)\s+{_N}(?:\s*\+(?:{_U})?|(?:{_U})?(?:{_TO}{_N}(?:{_U})?)?)"
                        rf"|\b{_N}(?:{_U})?{_TO}{_N}{_U}"
                        rf"|\b{_N}\s*\+{_U}|\b{_N}{_U}\s*\+"
                        rf"|\b{_N}(?:{_U})?(?:\s+old)?\s+(?:and|or)\s+(?:up|older|over|above)\b"
                        rf"|\b{_N}{_U}[\s-]*olds\b", re.I)
_AGE_VALUE = re.compile(rf"({_N})(?:\s*\+)?((?:{_U})?)", re.I)            # "18+ months" -> 18, months
_PRODUCT_AGE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*(?:[-–]\s*(\d+(?:\.\d+)?)|\+)")
_AGE_TOL = 0.01         # years; f['age'] bounds are rounded (1 month -> "0.0833333")


# Claims about the parent's constraints and safety must come from the evidence, never from the request (round 5b):
# the base small models wrote "has no small parts", "no batteries needed", "safe for newborns" from the parent's wish.
CONSTRAINT_CLAIMS = {          # assertions that a constraint is satisfied / the toy is safe
    "small_parts": r"\b(?:no|without|free of|(?:doesn'?t|does not|do not|don'?t) (?:have|contain))\s+(?:any\s+)?(?:small|tiny|loose)\s+(?:parts?|pieces?)\b"
                   r"|\bsafe (?:for|to) (?:newborns?|babies|infants|toddlers|chew|mouth)\b|\bchok(?:e|ing)[- ]free\b",
    "batteries": r"\b(?:no|without|(?:doesn'?t|does not|do not|don'?t)\s+(?:need|require|use))\s+(?:any\s+)?batter(?:y|ies)\b"
                 r"|\bbatter(?:y|ies)[- ](?:free|not (?:needed|required))\b",
    "noise": r"\b(?:not|isn'?t|is not|never)\s+(?:too\s+|very\s+|overly\s+)?(?:noisy|loud)\b|\bquiet\b|\bsilent\b",
    "screens": r"\bscreen[- ]free\b|\b(?:no|without)\s+(?:any\s+)?(?:screens?|screen time|apps?|tablets?|electronics|gadgets)\b"
               r"|\boff (?:the )?screens?\b|\bnot (?:an? )?electronic\b|\bnon[- ]electronic\b",
    "mess": r"\bmess[- ]free\b|\b(?:no|without|not)\s+(?:any\s+)?(?:mess|messy)\b",
    "safety": r"\b(?:completely|totally|perfectly|very|100%)?\s*safe\b|\bnon[- ]toxic\b|\bbpa[- ]free\b",
}
CONSTRAINT_WARNINGS = {        # evidence that contradicts such an assertion (final code review K9: polarity)
    "small_parts": r"\bchok(?:e|ing)\s+hazard\b|\b(?:contains?|has|have|with)\s+small (?:parts|pieces)\b"
                   r"|\bsmall (?:parts|pieces) (?:may|can|could|came|come)\b|\bnot (?:safe|suitable|recommended) for (?:children |kids |babies |toddlers )?under\b",
    "batteries": r"\b(?:requires?|needs?|uses?|runs on|powered by)\s+(?:\w+\s+)?(?:aa|aaa|lr44|button[- ]cell)?\s*batter(?:y|ies)\b"
                 r"|\bbattery[- ](?:operated|powered)\b|(?<!no )(?<!without )\bbatteries (?:are )?(?:required|included|needed)\b",
    "noise": r"(?<!not )(?<!n't )(?<!not too )(?<!not very )\b(?:loud|noisy)\b",
    "screens": r"(?<!no )(?<!without )\b(?:app|screen|tablet|bluetooth)s?\b(?![- ]free)|\belectronic\b(?<!non-electronic)",
    "mess": r"(?<!no )(?<!not )\b(?:messy|mess)\b(?![- ]free)",
    "safety": r"\bnot safe\b|\bunsafe\b|\bdanger(?:ous)?\b|\bhazard\b|\bwarning\b",
}
# a sentence that only reports missing information is not a claim ("the listing doesn't say whether it is safe")
_HEDGE = re.compile(r"\b(?:doesn'?t|does not|didn'?t|did not|don'?t|do not)\s+(?:say|mention|specify|state|list|confirm)\b"
                    r"|\b(?:not|isn'?t|aren'?t)\s+(?:mentioned|stated|listed|specified|clear)\b|\bplease check\b|\bunclear\b"
                    r"|\bno information\b|\bwe can'?t confirm\b", re.I)
_CONSTRAINT_RES = {k: re.compile(v, re.I) for k, v in CONSTRAINT_CLAIMS.items()}
_WARNING_RES = {k: re.compile(v, re.I) for k, v in CONSTRAINT_WARNINGS.items()}


def constraint_problems(text: str, f: dict, qs: list[dict]) -> list[str]:
    """A constraint/safety claim in the text must be asserted by the evidence too, and the evidence must not warn
    about that constraint (code reviews: round 5b; final review K2/K3/K9)."""
    ev = evidence_block(f, qs)
    claimed = " ".join(x for x in re.split(r"(?<=[.!?])\s+", text) if not _HEDGE.search(x))   # skip hedged sentences
    out = []
    for k, rx in _CONSTRAINT_RES.items():
        if rx.search(claimed) and (not rx.search(ev) or _WARNING_RES[k].search(ev)):
            out.append(f"unsupported {k} claim")
    return out


_TAG = r"\[\s*R\d+(?:\s*(?:[,;&]|and)\s*R\d+)*\s*\]"


def _sentences(text: str) -> list[str]:
    """Split into sentences; a citation-only fragment ('... puzzles. [R1]') joins the sentence before it (K1)."""
    out = []
    for x in (y.strip() for y in re.split(r"(?<=[.!?])\s+", text.strip()) if y.strip()):
        if out and not re.sub(_TAG, "", x).strip(" .!?"):
            out[-1] = f"{out[-1]} {x}"
        else:
            out.append(x)
    return out


_REPORT_VERB = r"(?:says?|said|notes?|noted|mentions?|mentioned|reports?|reported|adds?|added|confirms?|confirmed|writes?|wrote|calls?|called|describes?|described|praises?|praised|loves?|loved)\b"


def _hypothesis(sentence: str) -> str:
    """'[R1] says it is sturdy' -> 'A reviewer says it is sturdy'; any other tag is just removed."""
    h = re.sub(rf"^\s*{_TAG}\s*(?={_REPORT_VERB})", "A reviewer ", sentence, flags=re.I)
    return re.sub(rf"\s*{_TAG}\s*", " ", h).strip()


@cache
def _nli(model_id: str):
    import torch
    from sentence_transformers import CrossEncoder
    m = CrossEncoder(model_id, device="mps" if torch.backends.mps.is_available() else "cpu")
    ent = next(i for i, lab in m.model.config.id2label.items() if lab.lower().startswith("entail"))
    return m, ent


def nli_sentences(text: str, f: dict, qs: list[dict]) -> list[tuple[str, float]]:
    """(sentence, P(entailed by the evidence)) for each sentence; citation tags are removed from the hypothesis."""
    cfg = load("explain")["claim_check"]["nli"]
    model, ent = _nli(cfg["model"])
    sents = _sentences(text)
    if not sents:
        return []
    premise = evidence_block(f, qs)
    probs = model.predict([(premise, _hypothesis(x)) for x in sents], apply_softmax=True)
    return [(x, float(p[ent])) for x, p in zip(sents, probs, strict=True)]


def verify(text: str, f: dict, qs: list[dict], mode: str | None = None) -> tuple[str | None, list[str]]:
    """Round-5b gates after the rule check. Returns (text to show or None for template, problems)."""
    cc = load("explain")["claim_check"]
    problems = constraint_problems(text, f, qs) if cc.get("constraint_claims") else []
    if problems:
        return None, problems
    mode = mode or cc.get("nli", {}).get("mode", "off")
    if mode == "off":
        return text, []
    thr = cc["nli"]["min_entail"]
    scored = nli_sentences(text, f, qs)
    weak = [x for x, p in scored if p < thr]
    if mode == "reject":
        return (None, [f"not entailed: {weak[0][:60]}"]) if weak else (text, [])
    kept = [x for x, p in scored if p >= thr]                  # keep_entailed
    return (" ".join(kept), [f"dropped {len(weak)} sentence(s)"] if weak else []) if kept else (None, ["no entailed sentence"])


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


def _canon(num: str | float) -> str:
    """A number as the claim check compares it: '6,600' == '6600' == 6600.0 and '4.40' == '4.4'."""
    v = float(num.replace(",", "")) if isinstance(num, str) else float(num)
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _plain(s: str) -> str:
    """Text as the claim check reads it: no citation labels or rating scale, and '5k' written out as 5000."""
    s = _SCALE.sub(" ", _CITE.sub(" ", s))
    return _THOUSANDS.sub(lambda m: _canon(float(m.group(1)) * 1000), s)


def _numbers(s: str) -> set[str]:
    return {_canon(n) for n in _NUM.findall(s)}


def _form_numbers(form: PreferenceForm | None) -> set[str]:
    """The parent's numbers the text may repeat: the form's child age (also in months under 3: '18 month old')
    and budget. Other numbers in the request are not allowed."""
    out: set[str] = set()
    if form is None:
        return out
    if form.child_age_years is not None:
        out.add(_canon(form.child_age_years))
        if form.child_age_years < 3:
            out.add(_canon(form.child_age_years * 12))
    if form.budget_max_lkr is not None:
        out.add(_canon(form.budget_max_lkr))
    return out


def _price_problems(text: str, price: str | None, budget: str | None) -> list[str]:
    """A money amount must be the listed price. The parent's budget may appear only where it is named as the
    budget ('your budget of Rs 7,000', 'your Rs 7,000 budget'), and 'under/within Rs X' - a claim that the price is
    at most X - needs a listed price of at most X."""
    problems = []
    for m in _MONEY.finditer(text):
        amount = _canon(m.group(1) or m.group(2) or m.group(3))
        if amount == price:
            continue
        pre = _CLAUSE_BREAK.split(text[:m.start(3) if m.group(3) else m.start()])[-1]
        if _COMPARE.search(pre):
            if price is not None and float(price) <= float(amount):
                continue
        elif amount == budget:
            words = _PRICE_WORD.findall(pre)
            if (words and words[-1].lower() in ("budget", "limit")) or _BUDGET_AFTER.match(text[m.end():]):
                continue
        problems.append(f"price not in evidence: {m.group(0).strip()}")
    return problems


def _age_values(phrase: str) -> list[float]:
    """Ages in years in an age phrase; a number without a unit takes the next one ('ages 6-18 months')."""
    vals, unit = [], ""
    for num, u in reversed(_AGE_VALUE.findall(phrase)):
        unit = u or unit
        vals.append(float(num) / 12 if "m" in unit.lower() else float(num))
    return vals


def _age_problems(text: str, age: str | None) -> list[str]:
    """Ages stated for the product must lie in its recommended range (f['age'], e.g. '3-8 years' or '8+ years')."""
    m = _PRODUCT_AGE.match(age or "")
    if not m:
        return []
    lo, hi = float(m.group(1)), float(m.group(2)) if m.group(2) else math.inf
    return [f"age outside {age}: {c.group(0).strip()}" for c in _AGE_CLAIM.finditer(text)
            if any(not lo - _AGE_TOL <= v <= hi + _AGE_TOL for v in _age_values(c.group(0)))]


def check(text: str, f: dict, qs: list[dict], request: str = "", form: PreferenceForm | None = None) -> list[str]:
    """Return a list of problems (empty = passes).

    - Every number in the text must appear in the evidence. Citation labels ([R1]) and the rating scale ('/5',
      'out of 5') do not count as numbers on either side. From the parent's request only the form's child age and
      budget are allowed (claim_check.allow_request_numbers); `request` is kept for backward compatibility and
      its other numbers are not allowed.
    - A money amount must be the listed price, or the form's budget named as the budget.
    - Ages stated for the product ('ages 3-5', '3+ years', '4 and up', '2 year olds') must lie in f['age'].
    - At least one review citation ([R1] or [R1, R2]) when quotes exist, and only ids that exist.
    """
    cc = load("explain")["claim_check"]
    clean = _plain(text)
    allowed = _numbers(_plain(evidence_block(f, qs)))
    budget = None
    if cc["allow_request_numbers"]:
        allowed |= _form_numbers(form)
        if form is not None and form.budget_max_lkr is not None:
            budget = _canon(form.budget_max_lkr)
    problems = [f"number not in evidence: {n.rstrip(',')}" for n in _NUM.findall(clean) if _canon(n) not in allowed]
    listed = _NUM.search(f.get("price") or "")
    problems += _price_problems(clean, _canon(listed.group()) if listed else None, budget)
    problems += _age_problems(clean, f.get("age"))
    cites = [c for group in _CITE.findall(text) for c in re.findall(r"R\d+", group)]
    if cc["require_citation"] and qs and not cites:
        problems.append("no review citation")
    ids = {q["id"] for q in qs}
    problems += [f"unknown citation {c}" for c in dict.fromkeys(cites) if c not in ids]
    if len(text.split()) < 8:
        problems.append("too short")
    return problems


@cache
def _base_slm(model_id: str, adapter: str | None = None):
    """The writer model: the base model, or (round 8) the base model with a fine-tuned LoRA adapter from models/."""
    from mlx_lm import load as mlx_load
    if adapter:
        from ..config import MODELS
        path = MODELS / adapter
        if not (path / "adapters.safetensors").exists():
            raise FileNotFoundError(f"writer adapter {path} not found (scripts/training/train_writer.py)")
        return mlx_load(model_id, adapter_path=str(path))
    return mlx_load(model_id)


def _writer_messages(request: str, ev: str, instructions: str, cfg: dict) -> list[dict]:
    msgs = [{"role": "system", "content": instructions}]
    if cfg["prompt"] == "v2" and instructions == INSTRUCTIONS:   # one worked example as a prior turn
        msgs += [{"role": "user", "content": EXAMPLE_INPUT}, {"role": "assistant", "content": EXAMPLE_OUTPUT}]
    msgs.append({"role": "user", "content": f"Parent request: {request}\n\n{ev}"})
    return msgs


def _write_local(request: str, ev: str, instructions: str, cfg: dict) -> tuple[str, dict]:
    """Round 6: the same messages sent to a local llama.cpp / MLX server (writer_opts backend: local)."""
    from .. import local_llm
    opts = {"local_model": cfg.get("local_model"), "format": cfg.get("format") or "gguf", "quant": cfg.get("quant"),
            "adapter": cfg.get("adapter")}
    text, usage = local_llm.chat(_writer_messages(request, ev, instructions, cfg), role="writer",
                                 max_tokens=cfg["max_tokens"], expect=local_llm.expected_identity(opts))
    return local_llm.strip_thinking(text).strip(), {
        "slm_tokens_in": usage["tokens_in"], "slm_tokens_out": usage["tokens_out"], "writer_model": cfg["local_model"],
        "writer_backend": "local", "prompt": cfg["prompt"], "finish_reason": usage.get("finish_reason"),
        "writer_opts": {k: cfg.get(k) for k in ("backend", "local_model", "format", "quant", "adapter", "prompt",
                                                "max_tokens", "nli_mode")}}


def _write_slm(request: str, ev: str, instructions: str = INSTRUCTIONS, opts: dict | None = None) -> tuple[str, dict]:
    cfg = _cfg(opts)
    if cfg.get("backend") == "local":
        return _write_local(request, ev, instructions, cfg)
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    model, tok = _base_slm(cfg["slm_model"], cfg.get("adapter"))
    msgs = _writer_messages(request, ev, instructions, cfg)
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    out = generate(model, tok, prompt=prompt, max_tokens=cfg["max_tokens"], sampler=make_sampler(temp=0.0), verbose=False)
    return out.strip(), {"slm_tokens_in": len(tok.encode(prompt)), "slm_tokens_out": len(tok.encode(out)),
                         "writer_model": cfg["slm_model"] + (f"+{cfg['adapter']}" if cfg.get("adapter") else ""),
                         "prompt": cfg["prompt"]}


class _Expl(BaseModel):
    text: str


def _write_llm(request: str, ev: str, instructions: str = INSTRUCTIONS) -> tuple[str, dict]:
    from .. import llm
    out, usage = llm.parse(load("llm")["comparison_model"], instructions, f"Parent request: {request}\n\n{ev}",
                           _Expl, purpose="explain", effort=load("llm")["effort"]["comparison"], max_tokens=2000)
    return out.text.strip(), {"tokens_in": usage["tokens_in"], "tokens_out": usage["tokens_out"], "usd": usage["usd"]}


def _failed_usage(e: Exception) -> dict:
    """Usage entry for a failed writer call: the error plus the billed tokens/USD an LLMFailure carries in .usage."""
    u = getattr(e, "usage", None)
    u = u if isinstance(u, dict) else {}
    return {"error": str(e), **{k: u[k] for k in ("tokens_in", "tokens_out", "usd") if k in u}}


def _generate(how: str, request: str, ev: str, opts: dict | None, free: bool = False) -> tuple[str, dict]:
    """Route to the writer model. Only 'slm' (local) and 'llm' (cloud) exist; any other name raises, so a misspelled
    writer falls back to the template instead of silently reaching the paid cloud writer (round 6, step 1)."""
    if how == "slm":
        return _write_slm(request, ev, FREE_INSTRUCTIONS if free else INSTRUCTIONS, opts)
    if how == "llm":
        return _write_llm(request, ev, FREE_INSTRUCTIONS) if free else _write_llm(request, ev)
    raise ValueError(f"unknown writer {how!r}")


def write_free(request: str, f: dict, how: str, opts: dict | None = None) -> tuple[str, dict]:
    """Ablation: the same writer model sees only the product title - no facts, no reviews, no claim check."""
    ev = f"Product: {f['title']}"
    try:
        return _generate(how, request, ev, opts, free=True)
    except Exception as e:  # noqa: BLE001
        return "", _failed_usage(e)


def write(request: str, form: PreferenceForm, f: dict, qs: list[dict], how: str, opts: dict | None = None) -> dict:
    ev = evidence_block(f, qs)
    t0 = time.perf_counter()
    try:
        text, usage = _generate(how, request, ev, opts)
    except Exception as e:  # noqa: BLE001 - any model failure falls back to the template (billed usage is kept)
        text, usage = "", _failed_usage(e)
    raw_text, repair_notes = text, []
    if text and _cfg(opts).get("guard") == "quote_repair":            # round 9: sentence-level repair before the checks
        from .repair import repair
        text, repair_notes = repair(text, f, qs)
    problems = check(text, f, qs, request, form) if text else ["generation failed"]
    shown_model = None
    if text and not problems:                                       # round-5b gates (constraint claims, local NLI)
        shown_model, gate_problems = verify(text, f, qs, mode=(opts or {}).get("nli_mode"))
        problems = gate_problems if shown_model is None else []
        if shown_model is not None and shown_model != text:          # keep_entailed changed the text: re-check it (K5/K7)
            problems = check(shown_model, f, qs, request, form)
        if shown_model is not None and gate_problems and not problems:
            usage = {**usage, "gate_notes": gate_problems}
    out = {"evidence": qs, "facts": f, "model_text": raw_text, "problems": problems, "latency_s": time.perf_counter() - t0, **usage}
    if repair_notes:
        out["repair_notes"] = repair_notes
    if problems:
        out.update(text=template.render(f, qs), source=f"template_fallback({how})")
    else:
        out.update(text=shown_model if shown_model is not None else text, source=how)
    return out
