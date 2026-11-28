"""Hard constraints from the preference form: age fit, budget, avoid-terms."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..catalog import lkr_to_usd
from ..config import load
from ..extract.schema import PreferenceForm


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


def avoid_ok(p: pd.DataFrame, avoid: list[str]) -> np.ndarray:
    ok = np.ones(len(p), bool)
    if not avoid:
        return ok
    terms = load("taxonomy")["avoid_terms"]
    text = p["search_text"]
    for a in avoid:
        if a == "batteries":
            br = p["batteries_required"].fillna("").str.lower()
            ok &= ~(br.str.startswith("yes") | text.str.contains("|".join(terms[a]), regex=True)).to_numpy()
        else:
            ok &= ~text.str.contains("|".join(terms[a]), regex=True).to_numpy()
    return ok


def mask(p: pd.DataFrame, form: PreferenceForm, use_avoid: bool = True) -> np.ndarray:
    m = age_ok(p, form.child_age_years) & budget_ok(p, form.budget_max_lkr)
    return m & avoid_ok(p, form.avoid) if use_avoid else m
