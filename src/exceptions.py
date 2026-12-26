"""Domain exception hierarchy for the Tripzy YouTube Travel RAG backend."""

from __future__ import annotations


class TravelRAGError(Exception):
    """Base error for all YouTube Travel RAG failures."""


class ConfigError(TravelRAGError):
    """Raised when configuration is missing or invalid."""


class IngestionError(TravelRAGError):
    """Raised when source discovery, conversion, or validation fails."""


class EmbeddingError(TravelRAGError):
    """Base error for embedding generation or vector validation failures."""


class InvalidVectorError(EmbeddingError):
    """Raised when an embedding vector fails dim/numeric/finite checks."""


class AuthError(EmbeddingError):
    """Raised on API authentication/authorization failures (fail fast)."""


class QuotaExhaustedError(EmbeddingError):
    """Raised on daily/hard quota exhaustion (do not waste retries)."""


class TransientAPIError(EmbeddingError):
    """Raised on retryable network/5xx/temporary rate-limit errors."""


class VectorStoreError(TravelRAGError):
    """Base error for vector storage operations."""


class VectorStoreCompatibilityError(VectorStoreError, ValueError):
    """Raised on model, dimension, task-config, or backend mismatch."""


class CitationValidationError(TravelRAGError):
    """Raised when a structured answer fails citation/schema validation."""
