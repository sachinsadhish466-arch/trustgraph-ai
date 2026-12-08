"""FAISS-backed Regulatory & Policy Knowledge Base Retriever with deterministic offline embeddings."""

import hashlib
import math
import re
from typing import Any

import faiss
import numpy as np

from rag.knowledge_base.documents import POLICY_DOCUMENTS
from rag.retrieval.base import VectorStoreAdapter

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
EMBED_DIM = 384


def _deterministic_embed(text: str) -> np.ndarray:
    """Project text tokens and bigrams into a normalized 384-dim dense vector via signed feature hashing."""
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    grams = tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % EMBED_DIM
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        weight = 1.0 + math.log1p(len(gram)) * 0.2
        vec[idx] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class PolicyVectorStore(VectorStoreAdapter):
    """FAISS inner-product index over official regulatory and governance documents."""

    def __init__(self, documents: list[dict[str, Any]] | None = None) -> None:
        self.documents = documents or POLICY_DOCUMENTS
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self._build_index()

    def _build_index(self) -> None:
        if not self.documents:
            return
        matrix = np.vstack(
            [
                _deterministic_embed(
                    f"{doc['title']} {doc['regulator']} {doc['domain']} {doc['content']}"
                )
                for doc in self.documents
            ]
        ).astype(np.float32)
        self.index.add(matrix)

    def search(
        self,
        query: str,
        *,
        domain: str | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if not self.documents:
            return []
        q_vec = _deterministic_embed(query).reshape(1, -1)
        scores, indices = self.index.search(q_vec, min(len(self.documents), max(top_k * 2, 5)))
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            if domain and doc["domain"] not in (domain, "all"):
                continue
            results.append(
                {
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "regulator": doc["regulator"],
                    "publication_date": doc["publication_date"],
                    "version": doc["version"],
                    "domain": doc["domain"],
                    "source": doc["source"],
                    "excerpt": doc["content"],
                    "relevance_score": round(float(score), 4),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        return self.documents


_vector_store: PolicyVectorStore | None = None


def get_policy_vector_store() -> PolicyVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = PolicyVectorStore()
    return _vector_store
