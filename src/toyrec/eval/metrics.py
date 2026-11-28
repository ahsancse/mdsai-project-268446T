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
    rel = {d for d, g in qrels.items() if g >= min_grade}
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / min(len(rel), k)   # capped: a perfect top-k scores 1.0


def precision_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10, min_grade: int = 1) -> float:
    return sum(qrels.get(d, 0) >= min_grade for d in ranked[:k]) / k


# --- extraction -------------------------------------------------------------------------------------------
def _num_match(pred, gold, tol: float) -> bool:
    if gold is None or pred is None:
        return pred is None and gold is None
    return abs(float(pred) - float(gold)) <= tol * max(1.0, abs(float(gold)))


def interests_f1(pred: list[str], gold: list[str]) -> float:
    """Soft set F1: a predicted topic matches a gold topic if either contains the other (cars ~ racing cars)."""
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    def hit(a, bs):
        return any(a in b or b in a or a.rstrip("s") == b.rstrip("s") for b in bs)
    p = sum(hit(a, gold) for a in pred) / len(pred)
    r = sum(hit(b, pred) for b in gold) / len(gold)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def form_scores(pred: dict, gold: dict) -> dict:
    s = {
        "age": float(_num_match(pred.get("child_age_years"), gold["child_age_years"], 0.1)),
        "budget": float(_num_match(pred.get("budget_max_lkr"), gold["budget_max_lkr"], 0.01)),
        "product_type": float(pred.get("product_type") == gold["product_type"]),
        "avoid": float(sorted(pred.get("avoid") or []) == sorted(gold["avoid"])),
        "interests_f1": interests_f1(pred.get("interests") or [], gold["interests"]),
    }
    s["exact_hard_fields"] = float(s["age"] and s["budget"] and s["product_type"] and s["avoid"])
    s["field_accuracy"] = float(np.mean([s["age"], s["budget"], s["product_type"], s["avoid"]]))
    return s
