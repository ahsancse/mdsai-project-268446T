"""Ranking and extraction metrics."""
from __future__ import annotations

import math

import numpy as np


def dcg(gains: list[float]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10) -> float:
    gains = [qrels.get(d, 0) for d in ranked[:k]]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10, min_grade: int = 1) -> float:
    """Standard pooled recall: relevant found in the top-k / all judged-relevant (code review C3).
    Its per-query ceiling is min(k, |rel|) / |rel|, so report it next to rcap@k."""
    rel = {d for d, g in qrels.items() if g >= min_grade}
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / len(rel)


def rcap_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10, min_grade: int = 1) -> float:
    """Capped recall (BEIR's R_cap@k): hits / min(|rel|, k). Equals P@k whenever >= k products are judged relevant.
    This is what rounds 1-3 reported under the name 'Recall@10'."""
    rel = {d for d, g in qrels.items() if g >= min_grade}
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / min(len(rel), k)


def precision_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10, min_grade: int = 1) -> float:
    return sum(qrels.get(d, 0) >= min_grade for d in ranked[:k]) / k


# --- extraction -------------------------------------------------------------------------------------------
def _num_match(pred, gold, tol: float) -> bool:
    if gold is None or pred is None:
        return pred is None and gold is None
    return abs(float(pred) - float(gold)) <= tol * max(1.0, abs(float(gold)))


GENERIC = {"toy", "toys", "set", "sets", "kit", "kits", "game", "games", "thing", "things", "stuff", "for", "and",
           "the", "a", "an", "of", "with", "play", "fun", "gift", "gifts"}


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("ches", "shes", "xes", "ses", "zes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _topic_tokens(topic: str) -> set[str]:
    import re
    toks = re.findall(r"[a-z0-9]+", topic.lower().replace("-", " "))
    content = {_stem(t) for t in toks if t not in GENERIC}
    return content or {_stem(t) for t in toks}


def _tok_match(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 4 and (a in b or b in a))


def topics_match(p: str, g: str) -> bool:
    """Topics match if they share a content-token stem (plural/hyphen-insensitive; partial only for stems >= 4 chars)."""
    tp, tg = _topic_tokens(p), _topic_tokens(g)
    return any(_tok_match(a, b) for a in tp for b in tg)


def interests_f1(pred: list[str], gold: list[str]) -> float:
    """Soft set F1 over topics (v2, 2026-11-28): 'ride on' ~ 'ride-on', 'jigsaw puzzle' ~ 'puzzles', 'dinos' ~ 'dinosaurs',
    but 'art' no longer matches 'party bags' (v1 compared whole strings with `in`)."""
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    p = sum(any(topics_match(a, b) for b in gold) for a in pred) / len(pred)
    r = sum(any(topics_match(b, a) for a in pred) for b in gold) / len(gold)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _age_match(pred, gold) -> bool:
    """Within half a month: absorbs months/12 rounding only (code review C6; was 10% relative)."""
    if gold is None or pred is None:
        return pred is None and gold is None
    return abs(float(pred) - float(gold)) < 0.5 / 12


def form_scores(pred: dict, gold: dict) -> dict:
    s = {
        "age": float(_age_match(pred.get("child_age_years"), gold["child_age_years"])),
        "budget": float(_num_match(pred.get("budget_max_lkr"), gold["budget_max_lkr"], 0.01)),
        "product_type": float(pred.get("product_type") == gold["product_type"]),
        "avoid": float(sorted(pred.get("avoid") or []) == sorted(gold["avoid"])),
        "interests_f1": interests_f1(pred.get("interests") or [], gold["interests"]),
    }
    s["exact_hard_fields"] = float(s["age"] and s["budget"] and s["product_type"] and s["avoid"])
    s["field_accuracy"] = float(np.mean([s["age"], s["budget"], s["product_type"], s["avoid"]]))
    # round 6: one reading score that includes interests (they explain most of the NDCG gap to the cloud model)
    s["score5"] = float(np.mean([s["age"], s["budget"], s["product_type"], s["avoid"], s["interests_f1"]]))
    return s
