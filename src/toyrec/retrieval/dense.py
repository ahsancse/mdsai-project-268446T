"""Dense (sentence-embedding) index. Embeddings are cached to data/amazon/indexes/dense.npy."""
from __future__ import annotations

from functools import cache

import numpy as np

from ..catalog import products
from ..config import INDEXES, load

PATH = INDEXES / "dense.npy"


@cache
def _encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(load("retrieval")["dense"]["model"], device=device)


def build() -> None:
    cfg = load("retrieval")["dense"]
    p = products()
    docs = (p["title"].fillna("") + ". " + p["subcategory"].fillna("") + ". " + p["doc_text"].fillna("")).str.slice(0, cfg["max_doc_chars"])
    emb = _encoder().encode(docs.tolist(), batch_size=cfg["batch_size"], normalize_embeddings=True,
                            show_progress_bar=True, convert_to_numpy=True)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(PATH, emb.astype(np.float16))


@cache
def _matrix() -> np.ndarray:
    if not PATH.exists():
        build()
    return np.load(PATH).astype(np.float32)


def search(query: str, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    cfg = load("retrieval")["dense"]
    k = k or cfg["candidates"]
    q = _encoder().encode([cfg["query_prefix"] + query], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = _matrix() @ q
    idx = np.argpartition(-sims, k)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]
