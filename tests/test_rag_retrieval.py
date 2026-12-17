"""Tests for embeddings, the ChromaDB index, and the retriever.

Uses the real local embedding model with a temporary index, so the project's
own chroma_db folder is never touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import settings
from rag.chunker import chunk_documents
from rag.document_loader import load_directory
from rag.embeddings import get_embedding_model
from rag.indexer import IndexingError, IndexStats, build_index, get_collection
from rag.retriever import RetrievalError, Retriever

COLLECTION = "test_kb"


@pytest.fixture(scope="module")
def indexed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, IndexStats]:
    """Build one temporary index shared by the tests in this module."""
    persist_dir = tmp_path_factory.mktemp("chroma")
    stats = build_index(persist_dir=persist_dir, collection_name=COLLECTION)
    return persist_dir, stats


@pytest.fixture(scope="module")
def retriever(indexed: tuple[Path, IndexStats]) -> Retriever:
    return Retriever(persist_dir=indexed[0], collection_name=COLLECTION)


# -------------------------------------------------------------- embeddings
def test_embeddings_are_normalized_384_dim() -> None:
    model = get_embedding_model()
    vector = model.embed_query("camera occlusion")
    assert len(vector) == model.dimension == 384
    assert sum(x * x for x in vector) == pytest.approx(1.0, abs=1e-3)


def test_similar_text_scores_higher() -> None:
    model = get_embedding_model()
    q = model.embed_query("Why does the camera give a wrong distance when its view is blocked?")
    near, far = model.embed_texts(
        ["Camera occlusion happens when dirt or glare blocks the lens.", "The recipe needs two eggs."]
    )
    assert sum(a * b for a, b in zip(q, near)) > sum(a * b for a, b in zip(q, far)) + 0.2


def test_embed_empty_inputs() -> None:
    model = get_embedding_model()
    assert model.embed_texts([]) == []
    with pytest.raises(ValueError):
        model.embed_query("   ")


# ------------------------------------------------------------------- index
def test_index_contains_every_chunk(indexed: tuple[Path, IndexStats]) -> None:
    persist_dir, stats = indexed
    assert (stats.documents, stats.chunks) == (3, 17)
    assert get_collection(persist_dir, COLLECTION).count() == 17


def test_rebuild_is_idempotent(tmp_path: Path) -> None:
    build_index(persist_dir=tmp_path, collection_name=COLLECTION)
    stats = build_index(persist_dir=tmp_path, collection_name=COLLECTION)
    assert stats.chunks == 17
    assert get_collection(tmp_path, COLLECTION).count() == 17


def test_empty_knowledge_dir_raises(tmp_path: Path) -> None:
    empty = tmp_path / "kb"
    empty.mkdir()
    with pytest.raises(IndexingError):
        build_index(knowledge_dir=empty, persist_dir=tmp_path / "db", collection_name=COLLECTION)


def test_missing_knowledge_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_index(knowledge_dir=tmp_path / "nope", persist_dir=tmp_path / "db")


def test_get_collection_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(IndexingError):
        get_collection(tmp_path, "does_not_exist")


# --------------------------------------------------------------- retrieval
@pytest.mark.parametrize(
    ("query", "acceptable"),
    [
        ("camera view blocked by dirt on the lens", {"sensor_failure_modes.md::000"}),
        ("radar ghost targets caused by guardrail reflections", {"sensor_failure_modes.md::002"}),
        ("timestamps not synchronized and stale measurement", {"sensor_failure_modes.md::003"}),
        ("why use the median instead of the mean for cross-checking", {"sensor_fusion.md::002"}),
        ("a sensor delivered no distance, dropout", {"sensor_failure_modes.md::005"}),
        (
            "calibration drift offset grows with distance",
            {"sensor_failure_modes.md::006", "sensor_fusion.md::003"},
        ),
    ],
)
def test_relevant_chunk_in_top_three(retriever: Retriever, query: str, acceptable: set[str]) -> None:
    top = {e.chunk_id for e in retriever.retrieve(query, top_k=3)}
    assert top & acceptable, f"{acceptable} not in {top}"


def test_results_are_ranked_and_complete(retriever: Retriever) -> None:
    results = retriever.retrieve("lidar spurious return", top_k=4)
    assert len(results) == 4
    assert [r.rank for r in results] == [1, 2, 3, 4]
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    for r in results:
        assert r.source.endswith(".md")
        assert r.section
        assert r.chunk_id.startswith(r.source + "::")
        assert r.text.startswith(" ".join(r.text.split("\n")[0].split()))
        assert r.chunk_id in r.citation and r.source in r.citation


def test_top_k_is_capped_by_index_size(retriever: Retriever) -> None:
    assert len(retriever.retrieve("sensor", top_k=100)) == 17


def test_exact_chunk_text_scores_near_one(retriever: Retriever) -> None:
    """Confirms the index uses cosine distance and score = 1 - distance."""
    chunk = chunk_documents(load_directory(settings.knowledge_base_dir))[5]
    best = retriever.retrieve(chunk.text, top_k=1)[0]
    assert best.chunk_id == chunk.chunk_id
    assert best.score > 0.99


def test_irrelevant_query_scores_lower(retriever: Retriever) -> None:
    relevant = retriever.retrieve("camera view blocked by dirt on the lens", top_k=1)[0].score
    irrelevant = retriever.retrieve("recipe for chocolate cake", top_k=1)[0].score
    assert irrelevant < relevant - 0.2


def test_min_score_filters_results(retriever: Retriever) -> None:
    assert retriever.retrieve("recipe for chocolate cake", top_k=5, min_score=0.5) == []
    kept = retriever.retrieve("camera occlusion", top_k=5, min_score=0.3)
    assert kept and all(r.score >= 0.3 for r in kept)
    assert [r.rank for r in kept] == list(range(1, len(kept) + 1))


def test_invalid_queries_rejected(retriever: Retriever) -> None:
    with pytest.raises(ValueError):
        retriever.retrieve("   ")
    with pytest.raises(ValueError):
        retriever.retrieve("camera", top_k=0)


def test_missing_index_raises_retrieval_error(tmp_path: Path) -> None:
    with pytest.raises(RetrievalError):
        Retriever(persist_dir=tmp_path, collection_name="nothing_here").retrieve("camera")