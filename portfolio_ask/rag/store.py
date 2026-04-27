"""
FAISS vector store — builds, persists, and queries the chunk index.

Design decisions:
- IndexFlatIP (inner product) on unit-normalized vectors ≡ cosine similarity.
  This is deliberately simple: no HNSW or IVF because our corpus is ~50 chunks,
  where brute-force is faster and exactly correct.
- Index + chunk list are pickled together as index.faiss + index.pkl.
- If run as __main__ (python -m portfolio_ask.rag.store --build), rebuilds index.
"""
from __future__ import annotations
import argparse
import pickle
from pathlib import Path

import faiss
import numpy as np

from portfolio_ask.rag.chunker import Chunk, load_all_chunks
from portfolio_ask.rag.embedder import embed_texts, embed_query

INDEX_PATH = Path("index.faiss")
META_PATH = Path("index.pkl")


def build_index(chunks: list[Chunk]) -> tuple[faiss.Index, list[Chunk]]:
    texts = [c.text for c in chunks]
    print(f"Embedding {len(texts)} chunks with MiniLM-L6-v2...")
    vectors = embed_texts(texts)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on unit vectors = cosine
    index.add(vectors)
    return index, chunks


def save_index(index: faiss.Index, chunks: list[Chunk]) -> None:
    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"Saved index: {INDEX_PATH} ({INDEX_PATH.stat().st_size // 1024} KB), {len(chunks)} chunks")


def load_index() -> tuple[faiss.Index, list[Chunk]]:
    if not INDEX_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "FAISS index not found. Run `make setup` or "
            "`python -m portfolio_ask.rag.store --build` first."
        )
    index = faiss.read_index(str(INDEX_PATH))
    with open(META_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


class VectorStore:
    """Thin wrapper around FAISS for retrieval with metadata."""

    def __init__(self):
        self._index: faiss.Index | None = None
        self._chunks: list[Chunk] | None = None

    def _ensure_loaded(self):
        if self._index is None:
            self._index, self._chunks = load_index()

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        chunk_type_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Returns top_k (chunk, score) tuples sorted by cosine similarity (desc).
        Optionally filters by chunk_type ('portfolio', 'news', 'glossary').
        """
        self._ensure_loaded()
        q_vec = embed_query(query)
        scores, indices = self._index.search(q_vec, min(top_k * 3, len(self._chunks)))

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            if chunk_type_filter and chunk.chunk_type != chunk_type_filter:
                continue
            results.append((chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    def retrieve_news_only(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        return self.retrieve(query, top_k=top_k, chunk_type_filter="news")

    def retrieve_portfolio_only(self, query: str, top_k: int = 16) -> list[tuple[Chunk, float]]:
        return self.retrieve(query, top_k=top_k, chunk_type_filter="portfolio")


# ─── CLI entrypoint ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build and save the FAISS index")
    args = parser.parse_args()

    if args.build:
        chunks = load_all_chunks()
        print(f"Loaded {len(chunks)} chunks "
              f"({sum(1 for c in chunks if c.chunk_type=='portfolio')} portfolio, "
              f"{sum(1 for c in chunks if c.chunk_type=='news')} news, "
              f"{sum(1 for c in chunks if c.chunk_type=='glossary')} glossary)")
        index, chunks = build_index(chunks)
        save_index(index, chunks)
        print("Index built successfully.")
