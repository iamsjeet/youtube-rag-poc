"""Hardened Gemini Embedding 2 service with exact-input cache identity.

Fixes the cache-key flaw where title/template changes with identical chunk text
could return a stale cached vector. Cache identity hashes the EXACT formatted
embedding input plus model name, output dimensions, task configuration, and
input-template version. Validates every vector for exact dim, numeric type,
and finiteness (rejects NaN, Inf, bool, empty). Uses atomic manifest persistence
with exclusive locking and secret-safe structured logging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    EMBEDDING_INPUT_TEMPLATE_VERSION,
    EMBEDDING_TASK_CONFIG,
    load_config,
    require_gemini_api_key,
)
from src.exceptions import (
    AuthError,
    EmbeddingError,
    InvalidVectorError,
    QuotaExhaustedError,
    TransientAPIError,
)
from src.io_utils import atomic_write_json, file_lock
from src.logging_utils import get_logger, log_event, new_run_id, sanitize_message

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_EMBEDDING_DIM = 768
MAX_RETRIES = 5
RETRY_AFTER_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)\s*s", re.I)


def format_document_for_embedding(title: str, chunk_text: str) -> str:
    """Format a chunk using the documented Gemini Embedding 2 document structure."""
    clean_title = (title or "Untitled").strip().replace("\n", " ")
    return f"title: {clean_title} | text: {chunk_text.strip()}"


def format_query_for_embedding(question: str) -> str:
    """Format a user query using the documented Gemini Embedding 2 QA structure."""
    return f"task: question answering | query: {question.strip()}"


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key_for_formatted_input(
    formatted_input: str,
    model_id: str,
    dim: int,
    task_config: str = EMBEDDING_TASK_CONFIG,
    template_version: str = EMBEDDING_INPUT_TEMPLATE_VERSION,
) -> str:
    """Canonical cache key representing the EXACT formatted input and config."""
    inp_hash = hash_text(formatted_input)
    return f"{inp_hash}:{model_id}:{dim}:{task_config}:{template_version}"


def cache_key_for_chunk(
    content_hash: str,
    model_id: str,
    dim: int,
    *,
    formatted_input: str | None = None,
    task_config: str = EMBEDDING_TASK_CONFIG,
    template_version: str = EMBEDDING_INPUT_TEMPLATE_VERSION,
) -> str:
    """Compute cache key; uses exact formatted input hash whenever provided."""
    basis = hash_text(formatted_input) if formatted_input is not None else content_hash
    return f"{basis}:{model_id}:{dim}:{task_config}:{template_version}"


def validate_vector(values: Any, expected_dim: int) -> list[float]:
    """Ensure vector has exact expected_dim and contains only finite real numbers."""
    if not isinstance(values, (list, tuple)):
        raise InvalidVectorError(f"Expected vector sequence, got {type(values).__name__}")
    if len(values) != expected_dim:
        raise InvalidVectorError(f"Expected {expected_dim}-dim vector, got {len(values)}")
    validated: list[float] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise InvalidVectorError(f"Non-numeric value at index {idx}: {type(val).__name__}")
        fval = float(val)
        if not math.isfinite(fval):
            raise InvalidVectorError(f"Non-finite value ({fval}) at index {idx}")
        validated.append(fval)
    return validated


def classify_embedding_error(exc: Exception) -> tuple[str, float | None]:
    """Classify embedding API exception into actionable policy category."""
    msg = sanitize_message(str(exc))
    lower = msg.lower()
    if any(
        tok in lower
        for tok in ("401", "403", "api_key_invalid", "permission_denied", "unauthenticated", "unauthorized")
    ):
        return "auth_error", None
    if any(tok in lower for tok in ("400", "invalid_argument", "invalid input")):
        return "invalid_input", None
    if "429" in lower or "resource_exhausted" in lower:
        if any(tok in lower for tok in ("per day", "daily", "rpd")):
            return "daily_quota_exhausted", None
        m = RETRY_AFTER_RE.search(msg)
        retry_after = float(m.group(1)) if m else 25.0
        return "rate_limited", retry_after
    if any(tok in lower for tok in ("503", "502", "504", "unavailable", "high demand")):
        return "temporarily_unavailable", None
    if any(tok in lower for tok in ("timeout", "connection", "network", "dns", "reset")):
        return "network_error", None
    return "unknown_error", None


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load embedding manifest safely, detecting corruption instead of silently swallowing it."""
    if not manifest_path.exists():
        return {"schema_version": "2.0", "embeddings": {}, "api_calls_total": 0, "updated_at": None}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("embeddings"), dict):
            raise ValueError("Manifest missing 'embeddings' dict")
        return data
    except Exception as exc:
        raise EmbeddingError(
            f"Corrupted embedding manifest at {manifest_path.name}: {sanitize_message(str(exc))}"
        ) from exc


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_write_json(manifest_path, manifest, indent=None)


def _build_http_options(timeout_seconds: float | None) -> Any:
    """Build google-genai HttpOptions with timeout in milliseconds (SDK 3.12.0+)."""
    if timeout_seconds is None:
        return None
    from google.genai import types

    return types.HttpOptions(timeout=max(1, int(round(timeout_seconds * 1000.0))))


def embed_single_text(
    client: Any,
    text: str,
    model_id: str = DEFAULT_EMBEDDING_MODEL,
    dim: int = DEFAULT_EMBEDDING_DIM,
    max_retries: int = MAX_RETRIES,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    timeout_seconds: float | None = 30.0,
) -> list[float]:
    """Generate and strictly validate one independent embedding vector with configured timeout & retries."""
    from google.genai import types

    if not text or not text.strip():
        raise EmbeddingError("Refusing to embed empty text")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be an int >= 0, got {max_retries!r}")

    logger = get_logger("embedder")
    http_opts = _build_http_options(timeout_seconds)
    cfg = types.EmbedContentConfig(output_dimensionality=dim, http_options=http_opts)
    total_attempts = max_retries + 1
    last_exc: Exception | None = None

    for attempt in range(1, total_attempts + 1):
        try:
            response = client.models.embed_content(
                model=model_id,
                contents=text,
                config=cfg,
            )
            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) != 1:
                raise InvalidVectorError(f"Expected exactly 1 embedding vector, got {len(embeddings)}")
            return validate_vector(list(embeddings[0].values), dim)
        except InvalidVectorError:
            raise
        except Exception as exc:
            last_exc = exc
            cat, retry_after = classify_embedding_error(exc)
            safe_msg = sanitize_message(str(exc))[:240]
            if cat == "auth_error":
                raise AuthError(f"Embedding authentication failed: {safe_msg}") from exc
            if cat == "daily_quota_exhausted":
                raise QuotaExhaustedError(f"Embedding daily quota exhausted: {safe_msg}") from exc
            if cat == "invalid_input":
                raise EmbeddingError(f"Embedding rejected invalid input: {safe_msg}") from exc
            if attempt >= total_attempts:
                break
            if cat == "rate_limited" and retry_after is not None:
                delay = min(max_delay, retry_after + random.uniform(0.5, 2.5))
            else:
                delay = min(max_delay, base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 1.5))
            log_event(
                logger,
                "embed_retry",
                attempt=f"{attempt}/{total_attempts}",
                category=cat,
                delay_s=round(delay, 2),
            )
            time.sleep(delay)

    raise TransientAPIError(
        f"Embedding failed after {total_attempts} attempts: {type(last_exc).__name__}: {sanitize_message(str(last_exc))[:240]}"
    )


def embed_query(
    question: str,
    client: Any | None = None,
    base_dir: Path | None = None,
    model_id: str | None = None,
    dim: int | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    base_delay: float | None = None,
    max_delay: float | None = None,
) -> list[float]:
    """Embed a user query using the documented Gemini Embedding 2 QA prompt and configured resilience."""
    root = base_dir or Path(__file__).resolve().parent.parent
    cfg = load_config(root)
    m_id = model_id or cfg.embedding_model
    d = dim or cfg.embedding_dim
    eff_timeout = cfg.api_timeout_seconds if timeout_seconds is None else timeout_seconds
    eff_retries = cfg.max_retries if max_retries is None else max_retries
    eff_base = cfg.retry_base_delay_seconds if base_delay is None else base_delay
    eff_max = cfg.retry_max_delay_seconds if max_delay is None else max_delay

    if client is None:
        api_key = require_gemini_api_key(root)
        from google import genai

        client = genai.Client(api_key=api_key, http_options=_build_http_options(eff_timeout))

    formatted = format_query_for_embedding(question)
    return embed_single_text(
        client,
        formatted,
        model_id=m_id,
        dim=d,
        max_retries=eff_retries,
        base_delay=eff_base,
        max_delay=eff_max,
        timeout_seconds=eff_timeout,
    )


def embed_chunks_resumable(
    chunks: list[dict[str, Any]],
    manifest_path: Path,
    client: Any,
    model_id: str = DEFAULT_EMBEDDING_MODEL,
    dim: int = DEFAULT_EMBEDDING_DIM,
    sleep_seconds: float = 0.75,
    task_config: str = EMBEDDING_TASK_CONFIG,
    template_version: str = EMBEDDING_INPUT_TEMPLATE_VERSION,
    max_retries: int = MAX_RETRIES,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    timeout_seconds: float | None = 30.0,
) -> tuple[list[list[float]], dict[str, int]]:
    """Embed chunks sequentially with exact-input SHA-256 caching, atomic writes, and locking."""
    logger = get_logger("embedder")
    run_id = new_run_id("emb")
    lock_path = manifest_path.parent / f".{manifest_path.name}.lock"

    with file_lock(lock_path, timeout_seconds=30.0, recover_stale=True):
        manifest = load_manifest(manifest_path)
        cache = manifest.setdefault("embeddings", {})
        vectors: list[list[float]] = []
        api_calls_this_run = 0
        cache_hits = 0

        for idx, ch in enumerate(chunks, start=1):
            doc_text = format_document_for_embedding(ch.get("title", ""), ch["text"])
            ck = cache_key_for_formatted_input(doc_text, model_id, dim, task_config, template_version)
            cached = cache.get(ck)
            if cached and isinstance(cached.get("values"), list):
                try:
                    vec = validate_vector(cached["values"], dim)
                    vectors.append(vec)
                    cache_hits += 1
                    continue
                except InvalidVectorError:
                    log_event(logger, "cache_entry_invalid", run_id, chunk_id=ch.get("chunk_id"))

            vec = embed_single_text(
                client,
                doc_text,
                model_id=model_id,
                dim=dim,
                max_retries=max_retries,
                base_delay=base_delay,
                max_delay=max_delay,
                timeout_seconds=timeout_seconds,
            )
            api_calls_this_run += 1
            manifest["api_calls_total"] = int(manifest.get("api_calls_total", 0)) + 1

            cache[ck] = {
                "chunk_id": ch["chunk_id"],
                "content_hash": ch["content_hash"],
                "formatted_input_hash": hash_text(doc_text),
                "model": model_id,
                "dim": dim,
                "task_config": task_config,
                "template_version": template_version,
                "values": vec,
            }
            save_manifest(manifest_path, manifest)
            vectors.append(vec)
            if idx % 5 == 0 or idx == len(chunks):
                log_event(
                    logger,
                    "embed_progress",
                    run_id,
                    done=f"{idx}/{len(chunks)}",
                    api_calls=api_calls_this_run,
                    cache_hits=cache_hits,
                )
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        stats = {
            "total_chunks": len(chunks),
            "api_calls_this_run": api_calls_this_run,
            "cache_hits": cache_hits,
            "api_calls_total_manifest": int(manifest.get("api_calls_total", 0)),
            "dim": dim,
        }
        return vectors, stats


def load_chunks_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embed chunks with Gemini Embedding 2 and upsert to vector DB")
    parser.add_argument("--dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent.parent
    cfg = load_config(base_dir)
    api_key = require_gemini_api_key(base_dir)
    model_id = args.model or cfg.embedding_model
    chunks = load_chunks_jsonl(base_dir / "chunks" / "chunks.jsonl")
    if args.smoke_test:
        chunks = chunks[:1]

    from google import genai

    client = genai.Client(api_key=api_key, http_options=_build_http_options(cfg.api_timeout_seconds))
    manifest_path = base_dir / "chunks" / "embedding_manifest.json"
    vectors, stats = embed_chunks_resumable(
        chunks,
        manifest_path,
        client,
        model_id=model_id,
        dim=args.dim,
        sleep_seconds=cfg.embedding_pacing_seconds,
        task_config=cfg.embedding_task_config,
        template_version=cfg.embedding_template_version,
        max_retries=cfg.max_retries,
        base_delay=cfg.retry_base_delay_seconds,
        max_delay=cfg.retry_max_delay_seconds,
        timeout_seconds=cfg.api_timeout_seconds,
    )
    print(f"Embedding stats: {json.dumps(stats)}")

    if not args.smoke_test:
        from src.vector_store import open_vector_store

        store = open_vector_store(
            cfg.resolved_vector_db_dir,
            collection_name=cfg.collection_name,
            expected_dim=args.dim,
            model_name=model_id,
            prefer_backend=cfg.vector_backend,
        )
        upserted = store.upsert_chunks(chunks, vectors)
        print(f"Vector store ({store.backend_name}): upserted={upserted}, total_count={store.count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
