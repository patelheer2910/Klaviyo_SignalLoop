"""Embedding-based retriever with positive AND negative signal pools.

This is the load-bearing 'feedback > finetuning' move:
  * positive pool = past generations with avg rating >= POS_THRESHOLD
                    (used as 'do this' few-shot examples)
  * negative pool = past generations with avg rating <= NEG_THRESHOLD
                    (used as 'avoid this' anti-examples)

Embedding backend:
  * Tries sentence-transformers (all-MiniLM-L6-v2) for high-quality semantic
    retrieval. Falls back to a deterministic hashed bag-of-words cosine
    similarity if the package isn't installed - the loop still runs end-to-end
    with zero ML deps, just less smart on synonyms.

Embeddings are cached per-generation-id in process memory so repeated calls
don't re-embed the corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import store

POS_THRESHOLD = 4.0
NEG_THRESHOLD = 2.5
MIN_RATINGS = 1

_MODEL = None
_BACKEND = None  # 'sbert' or 'hash'
_EMB_CACHE: dict = {}
_HASH_DIM = 256
_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "at",
    "with", "from", "by", "is", "are", "was", "were", "be", "this", "that",
    "it", "as", "who", "have", "has", "had", "but", "not", "no",
}


@dataclass
class Example:
    gen_id: int
    goal: str
    output: dict
    avg_rating: float
    n_ratings: int
    similarity: float


def _backend() -> str:
    global _BACKEND, _MODEL
    if _BACKEND is not None:
        return _BACKEND
    try:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        _BACKEND = "sbert"
    except Exception:
        _BACKEND = "hash"
    return _BACKEND


def _tokenize(text: str) -> list:
    out = []
    word = []
    for ch in text.lower():
        if ch.isalnum():
            word.append(ch)
        else:
            if word:
                out.append("".join(word))
                word = []
    if word:
        out.append("".join(word))
    return out


def _hash_embed(text: str) -> np.ndarray:
    vec = np.zeros(_HASH_DIM, dtype=np.float32)
    tokens = [t for t in _tokenize(text) if t not in _STOPWORDS]
    if not tokens:
        return vec
    for tok in tokens:
        idx = hash(tok) % _HASH_DIM
        sign = 1.0 if (hash("sign:" + tok) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def _embed(text: str) -> np.ndarray:
    if _backend() == "sbert":
        vec = _MODEL.encode([text], normalize_embeddings=True)[0]
        return np.asarray(vec, dtype=np.float32)
    return _hash_embed(text)


def _ensure_cached(rows: list) -> None:
    missing = [r for r in rows if r["id"] not in _EMB_CACHE]
    if not missing:
        return
    if _backend() == "sbert":
        texts = [r["goal"] for r in missing]
        vecs = _MODEL.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        for r, v in zip(missing, vecs):
            _EMB_CACHE[r["id"]] = np.asarray(v, dtype=np.float32)
    else:
        for r in missing:
            _EMB_CACHE[r["id"]] = _hash_embed(r["goal"])


def retrieve(goal: str, k_positive: int = 3, k_negative: int = 2) -> dict:
    """Return top-k positive and negative examples for a goal."""
    rows = store.all_generations_with_avg()
    rated = [r for r in rows if r["n_ratings"] >= MIN_RATINGS and r["avg_rating"] is not None]
    if not rated:
        return {"positive": [], "negative": []}

    _ensure_cached(rated)
    q = _embed(goal)

    scored = []
    for r in rated:
        sim = float(np.dot(q, _EMB_CACHE[r["id"]]))
        scored.append((sim, r))

    pos_pool = [(s, r) for s, r in scored if r["avg_rating"] >= POS_THRESHOLD]
    neg_pool = [(s, r) for s, r in scored if r["avg_rating"] <= NEG_THRESHOLD]

    pos_pool.sort(key=lambda x: x[0], reverse=True)
    neg_pool.sort(key=lambda x: x[0], reverse=True)

    def to_examples(pool, k):
        return [
            Example(
                gen_id=r["id"],
                goal=r["goal"],
                output=r["output"],
                avg_rating=r["avg_rating"],
                n_ratings=r["n_ratings"],
                similarity=s,
            )
            for s, r in pool[:k]
        ]

    return {
        "positive": to_examples(pos_pool, k_positive),
        "negative": to_examples(neg_pool, k_negative),
    }


def invalidate_cache() -> None:
    _EMB_CACHE.clear()
