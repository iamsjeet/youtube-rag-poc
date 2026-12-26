"""Retrieval service decoupling vector search, deduplication, and relevance gating."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from src.vector_store import VectorStore

MIN_TOP_K = 1
MAX_TOP_K = 50


@dataclass
class RetrievalResult:
    """Structured retrieval outcome with explicit relevance/context-limit status."""

    status: str  # "ok" | "no_results" | "low_relevance"
    chunks: list[dict[str, Any]] = field(default_factory=list)
    top_similarity: float | None = None
    filtered_out_low_sim: int = 0
    truncated_for_context_cap: int = 0
    total_context_chars: int = 0
    latency_ms: float = 0.0
    min_similarity_threshold: float | None = None
    max_context_chars: int = 12000


def validate_retrieval_overrides(
    *,
    top_k: int,
    min_similarity: float | None,
    max_context_chars: int,
) -> None:
    """Strictly validate runtime retrieval overrides."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < MIN_TOP_K or top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be an int in {MIN_TOP_K}..{MAX_TOP_K}, got {top_k!r}")
    if min_similarity is not None:
        if isinstance(min_similarity, bool) or not isinstance(min_similarity, (int, float)):
            raise ValueError(f"min_similarity must be a finite float in [-1, 1], got {min_similarity!r}")
        ms = float(min_similarity)
        if not math.isfinite(ms) or ms < -1.0 or ms > 1.0:
            raise ValueError(f"min_similarity must be finite in [-1, 1], got {min_similarity!r}")
    if isinstance(max_context_chars, bool) or not isinstance(max_context_chars, int) or max_context_chars < 1:
        raise ValueError(f"max_context_chars must be an int >= 1, got {max_context_chars!r}")


def deduplicate_chunks(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove exact duplicate chunks by content_hash (falling back to chunk_id)."""
    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []
    for item in items:
        h = (item.get("metadata") or {}).get("content_hash") or item.get("chunk_id")
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        kept.append(item)
    return kept


class Retriever:
    """Stateless retrieval orchestrator over a VectorStore and query embedder."""

    def __init__(
        self,
        store: VectorStore,
        embed_query_fn: Callable[[str], list[float]],
        default_top_k: int = 6,
        default_min_similarity: float | None = None,
        default_max_context_chars: int = 12000,
    ) -> None:
        validate_retrieval_overrides(
            top_k=default_top_k,
            min_similarity=default_min_similarity,
            max_context_chars=default_max_context_chars,
        )
        self.store = store
        self.embed_query_fn = embed_query_fn
        self.default_top_k = default_top_k
        self.default_min_similarity = default_min_similarity
        self.default_max_context_chars = default_max_context_chars

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: dict[str, str] | None = None,
        min_similarity: float | None = None,
        max_context_chars: int | None = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        k = self.default_top_k if top_k is None else top_k
        threshold = self.default_min_similarity if min_similarity is None else min_similarity
        char_cap = self.default_max_context_chars if max_context_chars is None else max_context_chars
        validate_retrieval_overrides(top_k=k, min_similarity=threshold, max_context_chars=char_cap)

        if not (question or "").strip():
            return RetrievalResult(
                status="no_results",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                min_similarity_threshold=threshold,
                max_context_chars=char_cap,
            )

        q_vec = self.embed_query_fn(question)
        raw_hits = self.store.query(q_vec, top_k=k, filters=filters)
        deduped = deduplicate_chunks(raw_hits)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not deduped:
            return RetrievalResult(
                status="no_results",
                latency_ms=elapsed_ms,
                min_similarity_threshold=threshold,
                max_context_chars=char_cap,
            )

        top_sim = max(float(h.get("similarity", 0.0)) for h in deduped)
        filtered_out = 0
        if threshold is not None:
            passing = [h for h in deduped if float(h.get("similarity", 0.0)) >= float(threshold)]
            filtered_out = len(deduped) - len(passing)
            if not passing:
                return RetrievalResult(
                    status="low_relevance",
                    chunks=[],
                    top_similarity=round(top_sim, 4),
                    filtered_out_low_sim=filtered_out,
                    latency_ms=elapsed_ms,
                    min_similarity_threshold=float(threshold),
                    max_context_chars=char_cap,
                )
            deduped = passing

        kept: list[dict[str, Any]] = []
        used_chars = 0
        truncated = 0
        for item in deduped:
            text = str(item.get("text") or "")
            if not kept and len(text) > char_cap:
                clipped = dict(item)
                clipped["text"] = text[:char_cap]
                kept.append(clipped)
                used_chars = char_cap
                truncated = len(deduped) - 1
                break
            if used_chars + len(text) > char_cap:
                truncated += 1
                continue
            kept.append(item)
            used_chars += len(text)

        return RetrievalResult(
            status="ok",
            chunks=kept,
            top_similarity=round(top_sim, 4),
            filtered_out_low_sim=filtered_out,
            truncated_for_context_cap=truncated,
            total_context_chars=used_chars,
            latency_ms=elapsed_ms,
            min_similarity_threshold=float(threshold) if threshold is not None else None,
            max_context_chars=char_cap,
        )
