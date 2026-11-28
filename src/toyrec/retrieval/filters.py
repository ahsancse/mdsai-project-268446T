"""Hard constraints from the preference form: age fit, budget, avoid-terms.

`mask` filters the candidates of a system; `violations` scores the same constraints of a (gold) form on a ranked list.
Avoid terms (configs/taxonomy.yaml avoid_terms) are matched in the product's own text as whole words, negated
mentions are ignored, and a term that the requested interests name is not applied.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import cache

import numpy as np
import pandas as pd

from ..catalog import lkr_to_usd
from ..config import load
from ..extract.schema import PreferenceForm

# A mention is negated when, inside its clause, a cue comes at most `avoid_negation_window` words before it ("no small
# parts", "not too loud", "no phone or tablet required", "reduces their screen time"), when 'non' is attached to it, or
# when 'free' follows it ("screen-free", "glitter free"). Punctuation and symbols (commas, brackets, bullets, emoji) and
# 'but' end a clause, so "not in use, put the slime back" still mentions slime. 'non' negates only the word it is
# attached to: "non-sticky slime" is slime.
_NEG_CUE = re.compile(r"\b(?:no(?!\s+(?:wonder|further|matter|doubt)\b)|not(?!\s+only\b)|never(?![\s-]+ending\b)"
                      r"|without|free (?:of|from)|away from|instead of|rather than|alternative to|reduc\w*"
                      r"|dont|doesnt|wont)\b|n['’]t\b")
_CLAUSE_BREAK = re.compile(r"[^\w\s'’\"“”/&+%-]|\s[-–—]+\s|\b(?:but|however|although|though|except)\b")
_NON = re.compile(r"\bnon[\s-]*$")
_FREE_AFTER = re.compile(r"\s*[-–]?\s*free\b")
_SCREENS_BEFORE = re.compile(r"\boff(?:[\s-]+(?:the|of))*[\s-]*$")      # "off the screen", "off-screen play"
_SCREENS_AFTER = re.compile(r"[\s-]+time\b")                             # "screen time", "less tablet time"
_WORD = re.compile(r"[\w'’]+")


def age_ok(p: pd.DataFrame, age: float | None) -> np.ndarray:
    if age is None:
        return np.ones(len(p), bool)
    slack = load("retrieval")["filters"]["age_slack_years"]
    return ((p["age_min_years"].to_numpy() - slack <= age) & (age <= p["age_hi"].to_numpy())).astype(bool)


def budget_ok(p: pd.DataFrame, budget_lkr: float | None) -> np.ndarray:
    """Unknown price passes (a quarter of products have none); known price must be within budget."""
    if budget_lkr is None:
        return np.ones(len(p), bool)
    price = p["price"].to_numpy()
    return np.isnan(price) | (price <= lkr_to_usd(budget_lkr))


@cache
def _term_patterns(avoid: str) -> tuple[re.Pattern, ...]:
    """avoid_terms[avoid] compiled to match whole words only: no letter may touch either end ('app' not in 'happy')."""
    return tuple(re.compile(rf"(?<![a-z])(?:{t})(?![a-z])") for t in load("taxonomy")["avoid_terms"].get(avoid, []))


def _negated(text: str, start: int, end: int, avoid: str) -> bool:
    if _FREE_AFTER.match(text, end) or (avoid == "screens" and _SCREENS_AFTER.match(text, end)):
        return True
    clause = _CLAUSE_BREAK.split(text[max(0, start - 200):start])[-1]
    if _NON.search(clause) or (avoid == "screens" and _SCREENS_BEFORE.search(clause)):
        return True
    window = load("taxonomy")["avoid_negation_window"]
    return any(len(_WORD.findall(clause, cue.end())) <= window for cue in _NEG_CUE.finditer(clause))


def _mentions(text: str, avoid: str, patterns: Sequence[re.Pattern]) -> bool:
    """True if lowercase `text` mentions one of `patterns` at least once without negating it."""
    return any(not _negated(text, m.start(), m.end(), avoid) for pat in patterns for m in pat.finditer(text))


def _own_text(p: pd.DataFrame) -> pd.Series:
    """The product's own words, lowercased (doc_text = title + features + description). The category labels in
    search_text are left out: they name a whole shelf ('Remote & App Controlled Vehicles'), not this product."""
    return p["doc_text" if "doc_text" in p else "search_text"].fillna("").astype(str).str.lower()


def avoid_ok(p: pd.DataFrame, avoid: list[str], interests: Iterable[str] = ()) -> np.ndarray:
    """True for products that break none of the `avoid` constraints.

    A product breaks an avoid value when its own text mentions one of the value's terms without negating it. A term
    that a requested interest names is not applied: interests ['slime'] with avoid ['mess'] keep slime but still drop
    glitter. For batteries a filled `batteries_required` field decides: 'No...' passes and 'Yes...' fails.
    """
    ok = np.ones(len(p), bool)
    if not avoid:
        return ok
    wanted = [str(i).lower() for i in interests or ()]
    text = _own_text(p).to_numpy()
    for a in avoid:
        pats = [pt for pt in _term_patterns(a) if not any(_mentions(i, a, (pt,)) for i in wanted)]
        hit = np.array([_mentions(t, a, pats) for t in text], bool)
        if a == "batteries" and "batteries_required" in p:
            br = p["batteries_required"].fillna("").astype(str).str.strip().str.lower()
            hit = (hit & ~br.str.startswith("no").to_numpy(bool)) | br.str.startswith("yes").to_numpy(bool)
        ok &= ~hit
    return ok


def mask(p: pd.DataFrame, form: PreferenceForm, use_avoid: bool = True) -> np.ndarray:
    m = age_ok(p, form.child_age_years) & budget_ok(p, form.budget_max_lkr)
    return m & avoid_ok(p, form.avoid, form.interests) if use_avoid else m


def violations(rows: pd.DataFrame, form: PreferenceForm) -> dict[str, float]:
    """Share of `rows` that break each hard constraint of `form`: 'age', 'budget', 'avoid', and 'any' (at least one).

    The evaluation passes the gold form to score violation@10. These are the checks `mask` applies, so avoid is a
    keyword reading of the product text, and a system that filters with the right form scores 0 on it by construction.
    An empty list scores 0.
    """
    if len(rows) == 0:
        return {"age": 0.0, "budget": 0.0, "avoid": 0.0, "any": 0.0}
    bad = {"age": ~age_ok(rows, form.child_age_years), "budget": ~budget_ok(rows, form.budget_max_lkr),
           "avoid": ~avoid_ok(rows, form.avoid, form.interests)}
    bad["any"] = bad["age"] | bad["budget"] | bad["avoid"]
    return {k: float(v.mean()) for k, v in bad.items()}
