"""Transparent scoring: a weighted sum of visible components, so every rank can be explained.

score = w_retrieval * retrieval + w_type * type_match + w_interest * interest_match + w_rating * rating
All weights live in configs/retrieval.yaml (scorer section).
"""
from __future__ import annotations

import re

import numpy as np

from ..catalog import products
from ..config import load
from ..extract.schema import PreferenceForm


def components(cand: np.ndarray, form: PreferenceForm) -> dict[str, np.ndarray]:
    cfg = load("retrieval")["scorer"]
    p = products().iloc[cand]
    n = len(cand)
    retrieval = 1.0 - np.arange(n) / max(n - 1, 1)                     # candidates arrive in fused-rank order
    if form.product_type:
        subs = set(load("taxonomy")["product_types"][form.product_type])
        type_match = p["subcategory"].isin(subs).to_numpy().astype(float)
    else:
        type_match = np.zeros(n)
    if form.interests:
        text = (p["title"].fillna("") + " " + p["leaf_category"].fillna("")).str.lower().to_numpy()
        pats = [re.compile(rf"\b{re.escape(i.rstrip('s'))}") for i in form.interests]
        interest = np.array([sum(bool(pt.search(t)) for pt in pats) / len(pats) for t in text])
    else:
        interest = np.zeros(n)
    m, c = cfg["rating_prior_mean"], cfg["rating_prior_count"]
    bayes = (p["average_rating"].fillna(m) * p["rating_number"].fillna(0) + m * c) / (p["rating_number"].fillna(0) + c)
    rating = ((bayes - 3.0) / 2.0).clip(0, 1).to_numpy()
    return {"retrieval": retrieval, "type_match": type_match, "interest_match": interest, "rating": rating}


def score(cand: np.ndarray, form: PreferenceForm, overrides: dict | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    cfg = {**load("retrieval")["scorer"], **(overrides or {})}
    comp = components(cand, form)
    total = (cfg["w_retrieval"] * comp["retrieval"] + cfg["w_type"] * comp["type_match"]
             + cfg["w_interest"] * comp["interest_match"] + cfg["w_rating"] * comp["rating"])
    return total, comp


def rerank(cand: np.ndarray, form: PreferenceForm, overrides: dict | None = None) -> np.ndarray:
    k = load("retrieval")["scorer"]["candidates"]
    head, tail = cand[:k], cand[k:]
    total, _ = score(head, form, overrides)
    order = np.argsort(-total, kind="stable")
    return np.concatenate([head[order], tail])
