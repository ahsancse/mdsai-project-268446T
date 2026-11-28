"""Evidence selection (rules, no model): product facts plus the most relevant review sentences."""
from __future__ import annotations

import html
import re

from ..catalog import products, reviews_by_product, usd_to_lkr
from ..extract.schema import PreferenceForm

_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-z]+")
_NEWLINE = re.compile(r"\r\n?|\n")
_BR_PARA = re.compile(r"(?:<br\s*/?>\s*){2,}", re.I)      # two or more line breaks: a paragraph break
_BR = re.compile(r"<br\s*/?>", re.I)                      # one line break: usually a sentence wrapped mid-way


def clean_review(text: str) -> str:
    """Review text as plain prose. HTML entities are unescaped ('&#34;' -> '"'); a run of two or more line breaks
    ('<br /><br />') becomes a paragraph break (a sentence boundary) and a single '<br />' a space, so a sentence
    wrapped across lines stays whole."""
    if not isinstance(text, str):
        return ""
    t = _NEWLINE.sub("<br />", html.unescape(text))
    return _BR.sub(" ", _BR_PARA.sub("\n", t))


def facts(asin: str) -> dict:
    row = products().set_index("parent_asin").loc[asin]
    age = f"{row.age_min_years:g}+" if row.age_max_years != row.age_max_years else f"{row.age_min_years:g}-{row.age_max_years:g}"
    lkr = usd_to_lkr(row.price)
    return {"asin": asin, "title": row.title, "category": row.subcategory, "age": f"{age} years",
            "price": None if lkr is None else f"Rs {lkr:,.0f}", "rating": f"{row.average_rating:.1f}/5 from {row.rating_number:,} ratings",
            "batteries": row.batteries_required if isinstance(row.batteries_required, str) else None}


def quotes(asin: str, request: str, form: PreferenceForm, n: int = 3, max_chars: int = 220) -> list[dict]:
    """Pick review sentences for the explanation. Sentences from 4-5 star reviews come first (lower-rated ones only
    fill slots that positive reviews cannot); within each group, rank by overlap with the request and interests,
    then helpful votes and verified purchase. Review text is cleaned of HTML (clean_review) before splitting."""
    revs = reviews_by_product().get(asin)
    if revs is None:
        return []
    want = set(_WORD.findall(request.lower())) | {w for i in form.interests for w in _WORD.findall(i)}
    want = {w for w in want if len(w) > 3}
    cands = []
    for r in revs.itertuples():
        for s in _SENT.split(clean_review(r.text)):
            s = " ".join(s.split())
            if not 40 <= len(s) <= max_chars:
                continue
            overlap = len(want & set(_WORD.findall(s.lower())))
            score = overlap * 2 + min(r.helpful_vote, 20) * 0.1 + (r.rating >= 4) * 1.0 + r.verified_purchase * 0.3
            cands.append((score, s, int(r.rating)))
    cands.sort(key=lambda x: (x[2] < 4, -x[0]))      # positive reviews first, then by score (stable on ties)
    out, seen = [], set()
    for _score, s, rating in cands:
        key = s[:40].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": f"R{len(out) + 1}", "text": s, "rating": rating})
        if len(out) == n:
            break
    return out
