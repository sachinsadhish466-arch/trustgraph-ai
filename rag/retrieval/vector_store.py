"""FAISS-backed Regulatory & Policy Knowledge Base Retriever with deterministic offline embeddings."""

import hashlib
import math
from pathlib import Path
import re
from typing import Any

import faiss
import numpy as np
import pandas as pd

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


class GnotheiaContextStore:
    """FAISS index over GNOTHEIA v2 synthetic property-insurance claim scenarios and policy rules."""

    DEFAULT_PARQUET = Path("data/raw/insurance/gnotheia/v2/train.parquet")

    def __init__(
        self,
        parquet_path: str | Path | None = None,
        max_rows: int = 500,
    ) -> None:
        self.parquet_path = Path(parquet_path) if parquet_path else self.DEFAULT_PARQUET
        self.max_rows = max_rows
        self.contexts: list[dict[str, Any]] = []
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self._load_and_build()

    def _load_and_build(self) -> None:
        if not self.parquet_path.exists():
            return
        df = pd.read_parquet(self.parquet_path)
        if self.max_rows > 0 and len(df) > self.max_rows:
            df = df.iloc[: self.max_rows]
        vectors: list[np.ndarray] = []
        for row in df.itertuples(index=False):
            data = row.data if isinstance(row.data, dict) else {}
            claim_raw = data.get("claim")
            claim = claim_raw if isinstance(claim_raw, dict) else {}
            rules_raw = data.get("rules")
            rules = list(rules_raw) if rules_raw is not None else []
            ctx_raw = data.get("contextDocuments")
            ctx_docs = list(ctx_raw) if ctx_raw is not None else []
            rule_texts = [
                str(r.get("rule", "")) for r in rules[:3] if isinstance(r, dict) and r.get("rule")
            ]
            doc_snippet = ""
            if ctx_docs and isinstance(ctx_docs[0], dict):
                doc_snippet = str(ctx_docs[0].get("extractedDocumentContent", ""))[:260]
            note = str(getattr(row, "note", "") or "")
            damaged_desc = str(claim.get("damagedDescription") or claim.get("lossSummary") or "")
            excerpt_parts = [p for p in [damaged_desc, "; ".join(rule_texts), doc_snippet] if p]
            excerpt = " | ".join(excerpt_parts)[:600]
            record = {
                "doc_id": f"GNOTHEIA-V2-{row.id}",
                "claim_id": str(claim.get("claimId") or f"CLAIM-{row.id}"),
                "title": note or f"GNOTHEIA Scenario {row.id}",
                "note": note,
                "rules_count": len(rules),
                "context_docs_count": len(ctx_docs),
                "rules_preview": rule_texts,
                "excerpt": excerpt,
                "source": "gratex/GNOTHEIA-synthetic-insurance-dataset-v2 (Apache-2.0)",
            }
            self.contexts.append(record)
            vectors.append(_deterministic_embed(f"{note} {damaged_desc} {' '.join(rule_texts)} {doc_snippet}"))
        if vectors:
            self.index.add(np.vstack(vectors).astype(np.float32))

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.contexts:
            return []
        q_vec = _deterministic_embed(query).reshape(1, -1)
        scores, indices = self.index.search(q_vec, min(len(self.contexts), max(top_k, 1)))
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.contexts):
                continue
            item = dict(self.contexts[idx])
            item["relevance_score"] = round(float(score), 4)
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def stats(self) -> dict[str, Any]:
        return {
            "available": bool(self.contexts),
            "indexed_scenarios": len(self.contexts),
            "source_path": str(self.parquet_path),
        }


_gnotheia_store: GnotheiaContextStore | None = None


def get_gnotheia_context_store() -> GnotheiaContextStore:
    global _gnotheia_store
    if _gnotheia_store is None:
        _gnotheia_store = GnotheiaContextStore()
    return _gnotheia_store
