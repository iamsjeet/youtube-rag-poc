"""Centralized, validated runtime configuration for Tripzy YouTube Travel RAG.

Single authoritative source of defaults and validation rules. Reads runtime
overrides from environment variables (without printing or logging secrets).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.exceptions import ConfigError


def _check_finite_float(
    name: str,
    value: float,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a finite number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ConfigError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if (fval < min_value) if min_inclusive else (fval <= min_value):
            op = ">=" if min_inclusive else ">"
            raise ConfigError(f"{name} must be {op} {min_value}, got {value!r}")
    if max_value is not None:
        if (fval > max_value) if max_inclusive else (fval >= max_value):
            op = "<=" if max_inclusive else "<"
            raise ConfigError(f"{name} must be {op} {max_value}, got {value!r}")


# Authoritative schema & template version constants
DOCUMENT_SCHEMA_VERSION = "2.0"
CHUNK_SCHEMA_VERSION = "2.0"
EMBEDDING_INPUT_TEMPLATE_VERSION = "ge2_v2_title_text_qa"
EMBEDDING_TASK_CONFIG = "ge2_title_text_qa_v1"

ALLOWED_VECTOR_BACKENDS = {"sqlite_numpy", "chromadb"}
ALLOWED_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
ALLOWED_ENVS = {"local", "dev", "staging", "prod"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be a float, got {raw!r}") from exc


@dataclass(frozen=True)
class AppConfig:
    base_dir: Path
    environment: str = "local"
    log_level: str = "INFO"

    # Models
    video_model: str = "gemini-helium"
    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = 768
    embedding_template_version: str = EMBEDDING_INPUT_TEMPLATE_VERSION
    embedding_task_config: str = EMBEDDING_TASK_CONFIG
    rag_model: str = "gemini-3.5-flash-lite"
    rag_temperature: float = 0.1

    # Vector store
    vector_backend: str = "sqlite_numpy"
    collection_name: str = "tripzy_youtube_rag_pilot"
    vector_db_dir: Path | None = None
    sqlite_busy_timeout_ms: int = 5000

    # Chunking
    chunk_max_chars: int = 1600
    chunk_overlap_chars: int = 200
    chunk_schema_version: str = CHUNK_SCHEMA_VERSION

    # Retrieval
    retrieval_top_k: int = 6
    retrieval_min_similarity: float | None = None  # None until calibrated on labelled val set
    max_context_chars: int = 12000

    # API resilience & pacing
    api_timeout_seconds: float = 30.0
    max_retries: int = 5
    retry_base_delay_seconds: float = 2.0
    retry_max_delay_seconds: float = 60.0
    embedding_pacing_seconds: float = 0.75
    ingestion_pacing_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.environment not in ALLOWED_ENVS:
            raise ConfigError(f"Invalid environment {self.environment!r}; allowed: {sorted(ALLOWED_ENVS)}")
        if self.log_level.upper() not in ALLOWED_LOG_LEVELS:
            raise ConfigError(f"Invalid log_level {self.log_level!r}; allowed: {sorted(ALLOWED_LOG_LEVELS)}")
        if self.vector_backend not in ALLOWED_VECTOR_BACKENDS:
            raise ConfigError(
                f"Invalid vector_backend {self.vector_backend!r}; allowed: {sorted(ALLOWED_VECTOR_BACKENDS)}"
            )
        if not self.embedding_model.strip():
            raise ConfigError("embedding_model must not be empty")
        if (
            isinstance(self.embedding_dim, bool)
            or not isinstance(self.embedding_dim, int)
            or self.embedding_dim <= 0
            or self.embedding_dim > 3072
        ):
            raise ConfigError(f"embedding_dim must be an int in 1..3072, got {self.embedding_dim!r}")
        if not self.collection_name.strip():
            raise ConfigError("collection_name must not be empty")
        if (
            isinstance(self.chunk_max_chars, bool)
            or not isinstance(self.chunk_max_chars, int)
            or self.chunk_max_chars < 100
        ):
            raise ConfigError(f"chunk_max_chars must be an int >= 100, got {self.chunk_max_chars!r}")
        if (
            isinstance(self.chunk_overlap_chars, bool)
            or not isinstance(self.chunk_overlap_chars, int)
            or self.chunk_overlap_chars < 0
            or self.chunk_overlap_chars >= self.chunk_max_chars
        ):
            raise ConfigError(
                f"chunk_overlap_chars must be an int in [0, chunk_max_chars), got {self.chunk_overlap_chars!r}"
            )
        if (
            isinstance(self.retrieval_top_k, bool)
            or not isinstance(self.retrieval_top_k, int)
            or self.retrieval_top_k < 1
            or self.retrieval_top_k > 50
        ):
            raise ConfigError(f"retrieval_top_k must be an int in 1..50, got {self.retrieval_top_k!r}")
        if (
            isinstance(self.sqlite_busy_timeout_ms, bool)
            or not isinstance(self.sqlite_busy_timeout_ms, int)
            or self.sqlite_busy_timeout_ms < 0
        ):
            raise ConfigError(f"sqlite_busy_timeout_ms must be an int >= 0, got {self.sqlite_busy_timeout_ms!r}")
        _check_finite_float("rag_temperature", self.rag_temperature, min_value=0.0, max_value=2.0)
        if self.retrieval_min_similarity is not None:
            _check_finite_float(
                "retrieval_min_similarity", self.retrieval_min_similarity, min_value=-1.0, max_value=1.0
            )
        if (
            isinstance(self.max_context_chars, bool)
            or not isinstance(self.max_context_chars, int)
            or self.max_context_chars < 500
        ):
            raise ConfigError(f"max_context_chars must be an int >= 500, got {self.max_context_chars!r}")
        _check_finite_float("api_timeout_seconds", self.api_timeout_seconds, min_value=0.0, min_inclusive=False)
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
            or self.max_retries > 10
        ):
            raise ConfigError(f"max_retries must be an int in 0..10, got {self.max_retries!r}")
        _check_finite_float("retry_base_delay_seconds", self.retry_base_delay_seconds, min_value=0.0)
        _check_finite_float(
            "retry_max_delay_seconds",
            self.retry_max_delay_seconds,
            min_value=float(self.retry_base_delay_seconds),
        )
        _check_finite_float("embedding_pacing_seconds", self.embedding_pacing_seconds, min_value=0.0)
        _check_finite_float("ingestion_pacing_seconds", self.ingestion_pacing_seconds, min_value=0.0)

    @property
    def resolved_vector_db_dir(self) -> Path:
        return self.vector_db_dir or (self.base_dir / "vector_db")

    @property
    def api_timeout_ms(self) -> int:
        """HTTP request timeout in milliseconds (google-genai HttpOptions.timeout)."""
        return max(1, int(round(self.api_timeout_seconds * 1000.0)))

    def embedding_config_version(self) -> str:
        """Canonical identity string for embedding compatibility."""
        return (
            f"{self.embedding_model}|dim={self.embedding_dim}|"
            f"task={self.embedding_task_config}|tpl={self.embedding_template_version}"
        )

    def safe_dict(self) -> dict[str, Any]:
        """Serializable configuration snapshot (strictly credential-free)."""
        return {
            "environment": self.environment,
            "log_level": self.log_level,
            "video_model": self.video_model,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "embedding_template_version": self.embedding_template_version,
            "embedding_task_config": self.embedding_task_config,
            "rag_model": self.rag_model,
            "vector_backend": self.vector_backend,
            "collection_name": self.collection_name,
            "chunk_max_chars": self.chunk_max_chars,
            "chunk_overlap_chars": self.chunk_overlap_chars,
            "chunk_schema_version": self.chunk_schema_version,
            "retrieval_top_k": self.retrieval_top_k,
            "retrieval_min_similarity": self.retrieval_min_similarity,
            "max_context_chars": self.max_context_chars,
            "api_timeout_seconds": self.api_timeout_seconds,
            "max_retries": self.max_retries,
        }


def load_config(base_dir: Path | None = None, load_env_file: bool = True) -> AppConfig:
    """Load and validate AppConfig from environment (and optional local .env)."""
    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    if load_env_file:
        env_file = root / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)

    min_sim_raw = os.environ.get("RAG_MIN_SIMILARITY", "").strip()
    min_sim = float(min_sim_raw) if min_sim_raw else None

    vdb_dir_raw = os.environ.get("VECTOR_DB_DIR", "").strip()
    vdb_dir = Path(vdb_dir_raw) if vdb_dir_raw else None

    return AppConfig(
        base_dir=root,
        environment=os.environ.get("TRIPZY_RAG_ENV", "local").strip().lower() or "local",
        log_level=os.environ.get("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        video_model=os.environ.get("GEMINI_MODEL", "gemini-helium").strip() or "gemini-helium",
        embedding_model=os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2").strip() or "gemini-embedding-2",
        embedding_dim=_env_int("GEMINI_EMBEDDING_DIM", 768),
        rag_model=os.environ.get("GEMINI_RAG_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        rag_temperature=_env_float("GEMINI_RAG_TEMPERATURE", 0.1),
        vector_backend=os.environ.get("VECTOR_BACKEND", "sqlite_numpy").strip().lower() or "sqlite_numpy",
        collection_name=os.environ.get("VECTOR_COLLECTION_NAME", "tripzy_youtube_rag_pilot").strip()
        or "tripzy_youtube_rag_pilot",
        vector_db_dir=vdb_dir,
        sqlite_busy_timeout_ms=_env_int("SQLITE_BUSY_TIMEOUT_MS", 5000),
        chunk_max_chars=_env_int("CHUNK_MAX_CHARS", 1600),
        chunk_overlap_chars=_env_int("CHUNK_OVERLAP_CHARS", 200),
        retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 6),
        retrieval_min_similarity=min_sim,
        max_context_chars=_env_int("MAX_CONTEXT_CHARS", 12000),
        api_timeout_seconds=_env_float("API_TIMEOUT_SECONDS", 30.0),
        max_retries=_env_int("API_MAX_RETRIES", 5),
        retry_base_delay_seconds=_env_float("API_RETRY_BASE_DELAY", 2.0),
        retry_max_delay_seconds=_env_float("API_RETRY_MAX_DELAY", 60.0),
        embedding_pacing_seconds=_env_float("EMBEDDING_PACING_SECONDS", 0.75),
        ingestion_pacing_seconds=_env_float("INGESTION_PACING_SECONDS", 1.0),
    )


def require_gemini_api_key(base_dir: Path | None = None) -> str:
    """Return GEMINI_API_KEY without ever logging or embedding its value in errors."""
    if base_dir is not None:
        env_file = base_dir / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ConfigError("Required environment variable GEMINI_API_KEY is missing or empty.")
    return key
