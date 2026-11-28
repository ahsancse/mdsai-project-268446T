"""Phrase-level leakage check between training data and the evaluation requests.

Whole-message token Jaccard (the first check) cannot see a distinctive clause copied into a longer message
(code review: "copies his dad fixing things" from q066 appeared in distilled training rows). This check compares
content-word n-grams: stopwords, numbers and words every toy request shares (year, old, budget, ...) are removed
first, so only distinctive phrases can match.
"""
from __future__ import annotations

import json
import re
from functools import cache

from ..config import EVAL

GENERIC = {"a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "with", "my", "our", "his", "her", "their",
           "he", "she", "they", "it", "is", "are", "was", "be", "who", "that", "this", "something", "some", "any",
           "please", "pls", "thanks", "hi", "hello", "year", "years", "yr", "yrs", "yo", "old", "month", "months",
           "rs", "lkr", "budget", "under", "below", "max", "around", "about", "upto", "up", "toy", "toys", "gift",
           "kid", "kids", "child", "son", "daughter", "boy", "girl", "loves", "likes", "love", "like", "want", "need",
           "looking", "can", "you", "me", "i", "do", "does", "have", "has", "not", "no", "very", "so", "too", "also"}
_TOK = re.compile(r"[a-z]+")


def content_tokens(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in GENERIC]


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    toks = content_tokens(text)
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


@cache
def eval_ngrams(n: int = 3) -> frozenset:
    out = set()
    for line in open(EVAL / "queries" / "parent_requests.jsonl"):
        out |= ngrams(json.loads(line)["text"], n)
    return frozenset(out)


def leaks(text: str, n: int = 3) -> set[tuple[str, ...]]:
    """Content n-grams the text shares with any evaluation request (empty set = clean)."""
    return ngrams(text, n) & eval_ngrams(n)
