"""BM25 keyword index over product text (bm25s, English stemming)."""
from __future__ import annotations

from functools import cache

import bm25s
import numpy as np
import Stemmer

from ..catalog import products
from ..config import INDEXES, load

_STEM = Stemmer.Stemmer("english")
INDEX_DIR = INDEXES / "bm25"


def build() -> None:
    cfg = load("retrieval")["bm25"]
    corpus = products()["search_text"].tolist()
    tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=_STEM, show_progress=False)
    model = bm25s.BM25(k1=cfg["k1"], b=cfg["b"])
    model.index(tokens, show_progress=False)
    model.save(INDEX_DIR)


@cache
def _model() -> bm25s.BM25:
    if not (INDEX_DIR / "params.index.json").exists():
        build()
    return bm25s.BM25.load(INDEX_DIR)


def search(query: str, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (row indices into products(), scores), best first."""
    k = k or load("retrieval")["bm25"]["candidates"]
    q = bm25s.tokenize([query], stopwords="en", stemmer=_STEM, show_progress=False)
    if not q.vocab:                       # query had only stopwords
        return np.array([], dtype=int), np.array([])
    idx, scores = _model().retrieve(q, k=k, show_progress=False)
    keep = scores[0] > 0
    return idx[0][keep], scores[0][keep]
