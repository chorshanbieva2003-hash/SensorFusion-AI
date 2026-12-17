"""Central configuration for SensorFusion AI.

All values come from environment variables (loaded from a local .env file),
with safe defaults so the project runs even if .env is missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _get_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to a default."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    """Read a float environment variable, falling back to a default."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _resolve_path(value: str) -> Path:
    """Resolve a path relative to the project root unless it is absolute."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    ollama_base_url: str
    ollama_model: str
    llm_temperature: float
    embedding_model: str
    chroma_persist_dir: Path
    chroma_collection: str
    knowledge_base_dir: Path
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    max_retrieval_retries: int
    evidence_min_score: float
    llm_timeout_s: float
    llm_max_tokens: int


def load_settings() -> Settings:
    """Build a Settings object from the current environment."""
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        llm_temperature=_get_float("LLM_TEMPERATURE", 0.0),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        chroma_persist_dir=_resolve_path(os.getenv("CHROMA_PERSIST_DIR", "chroma_db")),
        chroma_collection=os.getenv("CHROMA_COLLECTION", "sensor_fusion_kb"),
        knowledge_base_dir=_resolve_path(os.getenv("KNOWLEDGE_BASE_DIR", "knowledge_base")),
        chunk_size=_get_int("CHUNK_SIZE", 800),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 120),
        retrieval_top_k=_get_int("RETRIEVAL_TOP_K", 4),
        max_retrieval_retries=_get_int("MAX_RETRIEVAL_RETRIES", 2),
        evidence_min_score=_get_float("EVIDENCE_MIN_SCORE", 0.30),
        llm_timeout_s=_get_float("OLLAMA_TIMEOUT_S", 120.0),
        llm_max_tokens=_get_int("LLM_MAX_TOKENS", 700),
    )


settings: Settings = load_settings()