"""Replaceable vector-store adapter interface (FAISS local default, Qdrant-ready)."""

from abc import ABC, abstractmethod
from typing import Any


class VectorStoreAdapter(ABC):
    """Abstract interface for policy & compliance knowledge-base retrieval."""

    @abstractmethod
    def search(self, query: str, *, domain: str | None = None, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k policy documents with provenance metadata."""

    @abstractmethod
    def list_documents(self) -> list[dict[str, Any]]:
        """Return all indexed documents."""
