"""Build and open the ChromaDB vector index of knowledge-base chunks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings

from config.settings import settings
from rag.chunker import chunk_documents
from rag.document_loader import load_directory
from rag.embeddings import EmbeddingModel, get_embedding_model

logger = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    """Raised when the index cannot be built or opened."""


@dataclass(frozen=True)
class IndexStats:
    """Summary of a completed indexing run."""

    documents: int
    chunks: int
    collection: str
    persist_dir: Path


def get_client(persist_dir: str | Path | None = None) -> ClientAPI:
    """Open (creating if needed) a persistent ChromaDB client."""
    path = Path(persist_dir) if persist_dir else settings.chroma_persist_dir
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection(
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> Collection:
    """Open an existing collection.

    Raises:
        IndexingError: If the collection does not exist.
    """
    name = collection_name or settings.chroma_collection
    client = get_client(persist_dir)
    try:
        return client.get_collection(name=name, embedding_function=None)
    except Exception as exc:  # chromadb raises version-specific error types
        raise IndexingError(
            f"Collection {name!r} not found. Build it with: python -m rag.indexer"
        ) from exc


def build_index(
    knowledge_dir: str | Path | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    embedder: EmbeddingModel | None = None,
    batch_size: int = 64,
) -> IndexStats:
    """Rebuild the vector index from the knowledge-base directory.

    Any existing collection with the same name is deleted first, so repeated
    runs never create duplicates or leave stale chunks behind.

    Raises:
        FileNotFoundError: If the knowledge-base directory does not exist.
        IndexingError: If no documents or chunks could be produced.
    """
    kb_dir = Path(knowledge_dir) if knowledge_dir else settings.knowledge_base_dir
    name = collection_name or settings.chroma_collection

    documents = load_directory(kb_dir)
    if not documents:
        raise IndexingError(f"No supported documents found in {kb_dir}")
    chunks = chunk_documents(documents)
    if not chunks:
        raise IndexingError("Documents were loaded but produced no chunks")

    model = embedder or get_embedding_model()
    client = get_client(persist_dir)

    try:
        client.delete_collection(name)
    except Exception:  # the collection simply did not exist yet
        logger.debug("No existing collection %r to delete", name)

    collection = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=model.embed_texts([c.text for c in batch]),
            metadatas=[c.metadata for c in batch],
        )

    path = Path(persist_dir) if persist_dir else settings.chroma_persist_dir
    return IndexStats(len(documents), len(chunks), name, path)


def main() -> None:
    """Command-line entry point: python -m rag.indexer."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    stats = build_index()
    print(f"Indexed {stats.documents} documents into {stats.chunks} chunks.")
    print(f"Collection: {stats.collection}")
    print(f"Location  : {stats.persist_dir}")


if __name__ == "__main__":
    main()