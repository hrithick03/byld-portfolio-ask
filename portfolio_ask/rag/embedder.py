"""
Sentence-transformer embedder.
Uses all-MiniLM-L6-v2: 80MB, CPU-fast, 384-dim embeddings.
We deliberately chose this over a provider embedding API to:
  1. Keep cost at zero (no per-token charge for embeddings).
  2. Keep the embedding step reproducible and offline-capable.
"""
from __future__ import annotations
import numpy as np
from functools import lru_cache


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model():
    """Lazy-load the model once; subsequent calls are instant."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings. Returns float32 numpy array of shape (N, 384).
    Normalizes to unit vectors for cosine similarity via inner product.
    """
    model = _get_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(embeddings, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string. Returns shape (1, 384)."""
    return embed_texts([query])
