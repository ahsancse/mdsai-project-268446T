"""Dense (sentence-embedding) index. Embeddings are cached to data/amazon/indexes/dense.npy."""
from __future__ import annotations

from functools import cache

import numpy as np

from ..catalog import products
from ..config import INDEXES, load

PATH = INDEXES / "dense.npy"


def settings(variant: str = "") -> dict:
    """Settings of the default embedding model, or of a named variant (configs/retrieval.yaml dense_variants)."""
    r = load("retrieval")
    if not variant:
        return dict(r["dense"])
    if variant not in r.get("dense_variants", {}):
        raise ValueError(f"unknown dense variant {variant!r}")
    return {**r["dense"], "doc_prefix": "", **r["dense_variants"][variant]}


def path(variant: str = ""):
    return PATH if not variant else INDEXES / f"dense_{variant}.npy"


@cache
def _encoder(variant: str = ""):
    import torch
    from sentence_transformers import SentenceTransformer
    cfg = settings(variant)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(cfg["model"], device=device, revision=cfg.get("revision"), trust_remote_code=False)


def build(variant: str = "") -> None:
    cfg = settings(variant)
    p = products()
    docs = (p["title"].fillna("") + ". " + p["subcategory"].fillna("") + ". " + p["doc_text"].fillna("")).str.slice(0, cfg["max_doc_chars"])
    emb = _encoder(variant).encode([cfg.get("doc_prefix", "") + d for d in docs.tolist()], batch_size=cfg["batch_size"],
                                   normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    path(variant).parent.mkdir(parents=True, exist_ok=True)
    np.save(path(variant), emb.astype(np.float16))


@cache
def _matrix(variant: str = "") -> np.ndarray:
    if not path(variant).exists():
        build(variant)
    return np.load(path(variant)).astype(np.float32)


def search(query: str, k: int | None = None, variant: str = "") -> tuple[np.ndarray, np.ndarray]:
    cfg = settings(variant)
    k = k or cfg["candidates"]
    q = _encoder(variant).encode([cfg["query_prefix"] + query], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = _matrix(variant) @ q
    idx = np.argpartition(-sims, k)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]
