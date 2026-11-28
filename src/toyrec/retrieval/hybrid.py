"""Reciprocal rank fusion of ranked lists."""
from __future__ import annotations

import numpy as np

from ..config import load


def rrf(*ranked: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    k = k or load("retrieval")["hybrid"]["rrf_k"]
    scores: dict[int, float] = {}
    for lst in ranked:
        for r, i in enumerate(lst):
            scores[int(i)] = scores.get(int(i), 0.0) + 1.0 / (k + r + 1)
    if not scores:
        return np.array([], dtype=int), np.array([])
    items = sorted(scores.items(), key=lambda x: -x[1])
    return np.array([i for i, _ in items]), np.array([s for _, s in items])
