"""Evidence selection (rules, no model): product facts plus the most relevant review sentences."""
from __future__ import annotations

import re

from ..catalog import products, reviews_by_product, usd_to_lkr
from ..extract.schema import PreferenceForm

_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z]+")


def facts(asin: str) -> dict:
    row = products().set_index("parent_asin").loc[asin]
    age = f"{row.age_min_years:g}+" if row.age_max_years != row.age_max_years else f"{row.age_min_years:g}-{row.age_max_years:g}"
    lkr = usd_to_lkr(row.price)
    return {"asin": asin, "title": row.title, "category": row.subcategory, "age": f"{age} years",
            "price": None if lkr is None else f"Rs {lkr:,.0f}", "rating": f"{row.average_rating:.1f}/5 from {row.rating_number:,} ratings",
            "batteries": row.batteries_required if isinstance(row.batteries_required, str) else None}


def quotes(asin: str, request: str, form: PreferenceForm, n: int = 3, max_chars: int = 220) -> list[dict]:
    """Rank review sentences by overlap with the request and interests, preferring helpful, positive, verified reviews."""
    revs = reviews_by_product().get(asin)
    if revs is None:
        return []
    want = set(_WORD.findall(request.lower())) | {w for i in form.interests for w in _WORD.findall(i)}
    want = {w for w in want if len(w) > 3}
    cands = []
    for r in revs.itertuples():
        for s in _SENT.split(r.text):
            s = s.strip()
            if not 40 <= len(s) <= max_chars:
                continue
            overlap = len(want & set(_WORD.findall(s.lower())))
            score = overlap * 2 + min(r.helpful_vote, 20) * 0.1 + (r.rating >= 4) * 1.0 + r.verified_purchase * 0.3
            cands.append((score, s, int(r.rating)))
    cands.sort(key=lambda x: -x[0])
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
