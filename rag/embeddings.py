"""Local text embeddings with Sentence Transformers (no API key needed)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config.settings import settings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded or used."""


class EmbeddingModel:
    """Lazy wrapper around a Sentence Transformers model.

    The underlying model is loaded on first use, so importing this module
    stays fast.
    """

    def __init__(self, model_name: str | None = None) -> None:
        """Remember the model name; the model itself loads on first use."""
        self.model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None

    def _load(self) -> SentenceTransformer:
        """Load the model once and reuse it."""
        if self._model is None:
            logger.info("Loading embedding model %s", self.model_name)
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbeddingError(
                    f"Could not load embedding model {self.model_name!r}: {exc}"
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        """Length of the embedding vectors."""
        model = self._load()
        getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension"
        )
        dim = getter()
        if dim is None:
            raise EmbeddingError("Embedding model did not report its dimension")
        return int(dim)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed several texts into normalized vectors."""
        if not texts:
            return []
        model = self._load()
        try:
            vectors = model.encode(
                list(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed: {exc}") from exc
        return [[float(x) for x in vector] for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        if not query.strip():
            raise ValueError("Query must be a non-empty string")
        return self.embed_texts([query])[0]


@lru_cache(maxsize=1)
def get_embedding_model() -> EmbeddingModel:
    """Return the shared EmbeddingModel instance."""
    return EmbeddingModel()