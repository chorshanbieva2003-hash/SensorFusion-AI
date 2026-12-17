"""Tests for configuration loading (environment variables and defaults)."""

import dataclasses
from pathlib import Path

import pytest

from config.settings import PROJECT_ROOT, load_settings

ENV_KEYS = [
    "OLLAMA_BASE_URL", "OLLAMA_MODEL", "LLM_TEMPERATURE", "EMBEDDING_MODEL",
    "CHROMA_PERSIST_DIR", "CHROMA_COLLECTION", "KNOWLEDGE_BASE_DIR", "CHUNK_SIZE",
    "CHUNK_OVERLAP", "RETRIEVAL_TOP_K", "MAX_RETRIEVAL_RETRIES", "EVIDENCE_MIN_SCORE",
    "OLLAMA_TIMEOUT_S", "LLM_MAX_TOKENS",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every setting from the environment so defaults are tested in isolation."""
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_defaults() -> None:
    s = load_settings()
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.ollama_model == "qwen2.5:3b"
    assert s.llm_temperature == 0.0
    assert s.embedding_model == "all-MiniLM-L6-v2"
    assert s.chroma_collection == "sensor_fusion_kb"
    assert (s.chunk_size, s.chunk_overlap) == (800, 120)
    assert (s.retrieval_top_k, s.max_retrieval_retries) == (4, 2)
    assert s.evidence_min_score == 0.30
    assert (s.llm_timeout_s, s.llm_max_tokens) == (120.0, 700)
    assert s.chroma_persist_dir == PROJECT_ROOT / "chroma_db"
    assert s.knowledge_base_dir == PROJECT_ROOT / "knowledge_base"


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    s = load_settings()
    assert (s.ollama_model, s.chunk_size, s.llm_temperature) == ("llama3.2:3b", 500, 0.2)


def test_blank_value_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "   ")
    assert load_settings().chunk_size == 800


def test_invalid_integer_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "abc")
    with pytest.raises(ValueError, match="CHUNK_SIZE"):
        load_settings()


def test_invalid_float_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVIDENCE_MIN_SCORE", "high")
    with pytest.raises(ValueError, match="EVIDENCE_MIN_SCORE"):
        load_settings()


def test_absolute_path_is_kept(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))
    assert load_settings().chroma_persist_dir == tmp_path


def test_relative_path_resolves_against_project_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", "somewhere")
    assert load_settings().knowledge_base_dir == PROJECT_ROOT / "somewhere"


def test_settings_are_immutable() -> None:
    s = load_settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(s, "chunk_size", 1)