"""Transparent scoring: a weighted sum of visible components, so every rank can be explained.

score = w_retrieval * retrieval + w_type * type_match + w_interest * interest_match + w_rating * rating
All weights live in configs/retrieval.yaml (scorer section).
"""
from __future__ import annotations

import re
from functools import cache

import numpy as np
import Stemmer

from ..catalog import products
from ..config import load
from ..extract.schema import PreferenceForm

_STEM = Stemmer.Stemmer("english")          # same stemmer as retrieval/bm25.py
_WORD = re.compile(r"[a-z0-9]+")


def _stems(text: str) -> str:
    return " " + " ".join(_STEM.stemWords(_WORD.findall(text.lower()))) + " "


@cache
def _stemmed_titles() -> np.ndarray:
    p = products()
    return np.array([_stems(t) for t in (p["title"].fillna("") + " " + p["leaf_category"].fillna(""))], dtype=object)


def interest_match(cand: np.ndarray, interests: list[str]) -> np.ndarray:
    """Share of interests whose stemmed words appear as whole words in the title / leaf category (code review C19:
    the old prefix regex matched 'cars' in 'cards' and 'mess' in 'Melissa')."""
    if not interests or not len(cand):
        return np.zeros(len(cand))
    phrases = [_stems(i) for i in interests]
    titles = _stemmed_titles()[cand]
    return np.array([sum(ph in t for ph in phrases) / len(phrases) for t in titles])


def components(cand: np.ndarray, form: PreferenceForm) -> dict[str, np.ndarray]:
    cfg = load("retrieval")["scorer"]
    p = products().iloc[cand]
    n = len(cand)
    retrieval = 1.0 - np.arange(n) / max(n - 1, 1)                     # candidates arrive in fused-rank order
    if form.product_type:                       # leaf-aware types (code review C16)
        type_match = np.array([form.product_type in s for s in p["ptypes"]], dtype=float)
    else:
        type_match = np.zeros(n)
    interest = interest_match(cand, form.interests)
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
