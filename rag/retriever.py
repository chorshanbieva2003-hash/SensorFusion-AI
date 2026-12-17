"""Semantic retrieval of technical evidence from the ChromaDB index."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chromadb.api.models.Collection import Collection

from config.settings import settings
from rag.embeddings import EmbeddingModel, get_embedding_model
from rag.indexer import IndexingError, get_collection


class RetrievalError(RuntimeError):
    """Raised when retrieval cannot be performed (e.g. the index is missing)."""


@dataclass(frozen=True)
class RetrievedEvidence:
    """One retrieved chunk with its source reference.

    Attributes:
        rank: 1-based position in the result list (1 = most similar).
        chunk_id: Stable chunk reference, e.g. "sensor_fusion.md::002".
        source: Source file name.
        section: Section heading the chunk came from.
        text: Chunk text, including its "Title > Section" header line.
        score: Cosine similarity to the query (higher is more similar).
    """

    rank: int
    chunk_id: str
    source: str
    section: str
    text: str
    score: float

    @property
    def citation(self) -> str:
        """Short human-readable reference for use in reports."""
        label = f"{self.source}, section '{self.section}'" if self.section else self.source
        return f"{label} [{self.chunk_id}]"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary representation."""
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "section": self.section,
            "text": self.text,
            "score": self.score,
            "citation": self.citation,
        }


class Retriever:
    """Finds the knowledge-base chunks most similar to a question."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
        embedder: EmbeddingModel | None = None,
        top_k: int | None = None,
    ) -> None:
        """Configure the retriever; the index is opened on first use."""
        self._persist_dir = persist_dir
        self._collection_name = collection_name
        self._embedder = embedder or get_embedding_model()
        self.top_k = settings.retrieval_top_k if top_k is None else top_k
        self._collection: Collection | None = None

    def _get_collection(self) -> Collection:
        """Open the collection once and reuse it."""
        if self._collection is None:
            try:
                self._collection = get_collection(self._persist_dir, self._collection_name)
            except IndexingError as exc:
                raise RetrievalError(str(exc)) from exc
        return self._collection

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedEvidence]:
        """Return the chunks most similar to the query, best first.

        Args:
            query: The diagnostic question or search text.
            top_k: Maximum number of results (default: settings.retrieval_top_k).
            min_score: If given, drop results scoring below this similarity.

        Raises:
            ValueError: If the query is empty or top_k is not positive.
            RetrievalError: If the index is missing, empty, or the query fails.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string")
        k = self.top_k if top_k is None else top_k
        if k <= 0:
            raise ValueError(f"top_k must be > 0, got {k}")

        collection = self._get_collection()
        total = collection.count()
        if total == 0:
            raise RetrievalError("The index is empty. Build it with: python -m rag.indexer")

        vector = self._embedder.embed_query(query)
        try:
            result = collection.query(
                query_embeddings=[vector],
                n_results=min(k, total),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RetrievalError(f"Vector search failed: {exc}") from exc

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        evidence: list[RetrievedEvidence] = []
        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            score = round(1.0 - float(distance), 4)
            if min_score is not None and score < min_score:
                continue
            meta = meta or {}
            evidence.append(
                RetrievedEvidence(
                    rank=len(evidence) + 1,
                    chunk_id=str(chunk_id),
                    source=str(meta.get("source", "")),
                    section=str(meta.get("section", "")),
                    text=text or "",
                    score=score,
                )
            )
        return evidence


def main() -> None:
    """Command-line demo: python -m rag.retriever "your question"."""
    if len(sys.argv) < 2:
        print('Usage: python -m rag.retriever "your question"')
        return
    for item in Retriever().retrieve(" ".join(sys.argv[1:]), top_k=3):
        print(f"{item.rank}. {item.score:.3f}  {item.chunk_id:32} {item.section}")


if __name__ == "__main__":
    main()