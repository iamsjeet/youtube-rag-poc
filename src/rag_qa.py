"""Grounded RAG QA CLI delegating core logic to TravelRAGService."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.citations import format_display_citation
from src.config import load_config, require_gemini_api_key
from src.embedder import embed_query
from src.service import (
    TravelRAGService,
    build_baseline_prompt,
    build_rag_prompt,
    make_gemini_generate_fn,
    parse_structured_answer,
)
from src.vector_store import open_vector_store

DEFAULT_RAG_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_TOP_K = 6

__all__ = [
    "DEFAULT_RAG_MODEL",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_K",
    "format_citation",
    "build_rag_prompt",
    "build_baseline_prompt",
    "answer_with_rag",
    "answer_without_rag",
    "main",
]


def format_citation(metadata: dict[str, Any]) -> str:
    """Backward-compatible wrapper returning canonical [video_id | ts] citation."""
    return format_display_citation(metadata)


def _parse_structured_answer(raw_text: str) -> tuple[str, list[dict[str, Any]], list[str], list[str]]:
    """Backward-compatible tuple helper."""
    p = parse_structured_answer(raw_text)
    return p["answer"], p["claims"], p["uncertainty_notes"], p["unsupported_info"]


def answer_with_rag(
    question: str,
    base_dir: Path,
    client: Any | None = None,
    store: Any | None = None,
    top_k: int | None = None,
    filters: dict[str, str] | None = None,
    rag_model: str | None = None,
    embedding_model: str | None = None,
    embedding_dim: int | None = None,
    min_similarity: float | None = None,
) -> dict[str, Any]:
    """Retrieve chunks, generate structured answer, and validate every citation strictly."""
    cfg = load_config(base_dir)
    model_id = rag_model or cfg.rag_model
    emb_model = embedding_model or cfg.embedding_model
    emb_dim = embedding_dim or cfg.embedding_dim

    if client is None:
        api_key = require_gemini_api_key(base_dir)
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=cfg.api_timeout_ms),
        )

    if store is None:
        store = open_vector_store(
            cfg.resolved_vector_db_dir,
            collection_name=cfg.collection_name,
            expected_dim=emb_dim,
            model_name=emb_model,
            prefer_backend=cfg.vector_backend,
            task_config=cfg.embedding_task_config,
            busy_timeout_ms=cfg.sqlite_busy_timeout_ms,
            read_only=True,
        )

    service = TravelRAGService(
        config=cfg,
        store=store,
        embed_query_fn=lambda q: embed_query(
            q,
            client=client,
            base_dir=base_dir,
            model_id=emb_model,
            dim=emb_dim,
            timeout_seconds=cfg.api_timeout_seconds,
            max_retries=cfg.max_retries,
            base_delay=cfg.retry_base_delay_seconds,
            max_delay=cfg.retry_max_delay_seconds,
        ),
        generate_fn=make_gemini_generate_fn(
            client,
            model_id=model_id,
            temperature=cfg.rag_temperature,
            timeout_seconds=cfg.api_timeout_seconds,
            max_retries=cfg.max_retries,
            base_delay=cfg.retry_base_delay_seconds,
            max_delay=cfg.retry_max_delay_seconds,
        ),
    )
    res = service.answer(question, top_k=top_k, filters=filters, min_similarity=min_similarity)
    res["model"] = model_id
    res["embedding_model"] = emb_model
    res["embedding_dim"] = emb_dim
    return res


def answer_without_rag(
    question: str,
    base_dir: Path,
    client: Any | None = None,
    rag_model: str | None = None,
) -> dict[str, Any]:
    """Run the identical answer model, temperature, and JSON schema without corpus context."""
    cfg = load_config(base_dir)
    model_id = rag_model or cfg.rag_model
    if client is None:
        api_key = require_gemini_api_key(base_dir)
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=cfg.api_timeout_ms),
        )

    gen_fn = make_gemini_generate_fn(
        client,
        model_id=model_id,
        temperature=cfg.rag_temperature,
        timeout_seconds=cfg.api_timeout_seconds,
        max_retries=cfg.max_retries,
        base_delay=cfg.retry_base_delay_seconds,
        max_delay=cfg.retry_max_delay_seconds,
    )
    raw_text, usage = gen_fn(build_baseline_prompt(question), True)
    parsed = parse_structured_answer(raw_text)
    return {
        "question": question,
        "mode": "baseline_no_rag",
        "model": model_id,
        "temperature": cfg.rag_temperature,
        "corpus_access": False,
        "schema_valid": parsed["schema_valid"],
        "schema_errors": parsed["schema_errors"],
        "evidence_status": parsed["evidence_status"],
        "answer": parsed["answer"],
        "claims": parsed["claims"],
        "uncertainty_notes": parsed["uncertainty_notes"],
        "unsupported_info": parsed["unsupported_info"],
        "usage": usage,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask a grounded travel question using YouTube RAG POC")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--video-id", type=str, default="")
    parser.add_argument("--chunk-type", type=str, default="")
    parser.add_argument("--language", type=str, default="")
    parser.add_argument("--verification-status", type=str, default="")
    parser.add_argument("--min-similarity", type=float, default=None)
    parser.add_argument("--with-baseline", action="store_true")
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent.parent
    filters = {
        k: v
        for k, v in {
            "video_id": args.video_id,
            "chunk_type": args.chunk_type,
            "language": args.language,
            "verification_status": args.verification_status,
        }.items()
        if v
    }

    rag_res = answer_with_rag(
        args.question, base_dir, top_k=args.top_k, filters=filters, min_similarity=args.min_similarity
    )
    cv = rag_res["citation_validation"]
    print("\n=== RAG ANSWER ===")
    print(
        f"Request: {rag_res.get('request_id')} | Model: {rag_res['model']} | Store: {rag_res['vector_store_backend']} | "
        f"Status: {rag_res.get('evidence_status')} | Fully traceable: {cv['fully_traceable']} "
        f"(visible_valid={len(cv['valid_visible_citations'])}, invalid={len(cv['invalid_citations'])}, "
        f"unshown_claims={len(cv['unshown_claim_evidence_ids'])})"
    )
    print(rag_res["answer"])
    print("\n=== RETRIEVED EVIDENCE ===")
    for idx, ch in enumerate(rag_res["retrieved_chunks"], start=1):
        print(
            f"{idx}. {ch['citation']} sim={ch['similarity']} type={ch['chunk_type']} "
            f"lang={ch['language']} status={ch['verification_status']}"
        )
    if args.with_baseline:
        base_res = answer_without_rag(args.question, base_dir)
        print("\n=== NON-RAG BASELINE (no corpus access) ===")
        print(base_res["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
