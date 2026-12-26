"""Deterministic, fine-grained provenance-preserving chunker.

Keeps continuous transcript passages chunked with overlap (max_chars=1600,
overlap_chars=200) while keeping point-in-time frame annotations, individual
POI observations, practical tips, summaries, and uncertainties independently
addressable — never merging unrelated events into a broad timestamp range.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import CHUNK_SCHEMA_VERSION, EMBEDDING_INPUT_TEMPLATE_VERSION, EMBEDDING_TASK_CONFIG
from src.markdown_adapter import PreparedDocument, PreparedSection, prepare_pilot_documents

DEFAULT_MAX_CHARS = 1600
DEFAULT_OVERLAP_CHARS = 200
PILOT_VIDEO_IDS: tuple[str, ...] = ("0WOAd9cdAUA", "6yCFruBXyMw")
INDIVIDUAL_EVIDENCE_TYPES = {"frame_annotation", "poi_evidence", "practical_tip", "uncertainty"}


def compute_content_hash(text: str) -> str:
    """Stable SHA-256 hash of normalized chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    devanagari = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    if devanagari > len(text) * 0.15:
        return max(1, int(len(text) / 2.6))
    return max(1, int(len(text) / 4.0))


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split text cleanly along line/sentence/word boundaries without slicing Devanagari."""
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            split_at = text.rfind("\n", start + max_chars // 2, end)
            if split_at == -1:
                for delim in ("। ", ". ", "? ", "! ", "; "):
                    pos = text.rfind(delim, start + max_chars // 2, end)
                    if pos != -1:
                        split_at = pos + len(delim) - 1
                        break
            if split_at == -1:
                split_at = text.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        ws = text.find(" ", next_start, end)
        start = ws + 1 if ws != -1 else next_start
    return parts


def _build_chunk_record(
    doc: PreparedDocument,
    sec: PreparedSection,
    piece: str,
    p_idx: int,
    p_count: int,
    seg_ids: list[str],
    start_ts: str | None,
    end_ts: str | None,
    point_ts: str | None,
    lang: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    embedding_config_version: str = f"gemini-embedding-2|dim=768|task={EMBEDDING_TASK_CONFIG}|tpl={EMBEDDING_INPUT_TEMPLATE_VERSION}",
) -> dict[str, Any]:
    c_hash = compute_content_hash(piece)
    # Deterministic ID reflecting source, section, chunk config, and content hash
    id_seed = (
        f"{doc.source_id}:{sec.section_id}:{p_idx}:{max_chars}:{overlap_chars}:{CHUNK_SCHEMA_VERSION}:{c_hash[:8]}"
    )
    chunk_id = f"{doc.video_id}_{sec.chunk_type}_{sec.section_id.split('_', 1)[-1]}_p{p_idx}_{hashlib.sha256(id_seed.encode('utf-8')).hexdigest()[:6]}"
    return {
        "chunk_id": chunk_id,
        "chunk_schema_version": CHUNK_SCHEMA_VERSION,
        "embedding_config_version": embedding_config_version,
        "video_id": doc.video_id,
        "source_id": doc.source_id or f"{doc.video_id}__{doc.source_type}",
        "video_url": doc.video_url,
        "title": doc.title,
        "channel_name": doc.channel_name,
        "language": lang,
        "chunk_type": sec.chunk_type,
        "evidence_type": sec.chunk_type,
        "source_type": sec.source_type,
        "source_file": doc.source_file,
        "start_timestamp": start_ts or "",
        "end_timestamp": end_ts or "",
        "point_timestamp": point_ts or "",
        "timestamp_available": bool(start_ts or end_ts or point_ts),
        "original_timestamp_raw": sec.original_timestamp_raw or "",
        "source_segment_ids": json.dumps(seg_ids),
        "verification_status": sec.verification_status,
        "caption_origin": sec.caption_origin,
        "track_type": sec.track_type,
        "evidence_modality": sec.evidence_modality,
        "is_visual_evidence": sec.is_visual_evidence,
        "is_transcript_evidence": sec.is_transcript_evidence,
        "part_index": p_idx,
        "part_count": p_count,
        "estimated_tokens": _estimate_tokens(piece),
        "content_hash": c_hash,
        "text": piece,
    }


def chunk_document(
    doc: PreparedDocument,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    embedding_config_version: str | None = None,
) -> list[dict[str, Any]]:
    """Convert one PreparedDocument into deterministic, independently addressable chunks."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError(f"overlap_chars must be in [0, max_chars), got {overlap_chars}")
    emb_ver = (
        embedding_config_version
        or f"gemini-embedding-2|dim=768|task={EMBEDDING_TASK_CONFIG}|tpl={EMBEDDING_INPUT_TEMPLATE_VERSION}"
    )
    chunks: list[dict[str, Any]] = []
    for sec in doc.sections:
        pieces = _split_long_text(sec.text, max_chars=max_chars, overlap_chars=overlap_chars)
        for p_idx, piece in enumerate(pieces, start=1):
            chunks.append(
                _build_chunk_record(
                    doc,
                    sec,
                    piece,
                    p_idx,
                    len(pieces),
                    list(sec.source_segment_ids),
                    sec.start_timestamp,
                    sec.end_timestamp,
                    sec.point_timestamp,
                    sec.language,
                    max_chars=max_chars,
                    overlap_chars=overlap_chars,
                    embedding_config_version=emb_ver,
                )
            )
    return chunks


def build_pilot_chunks_v2(
    base_dir: Path,
    video_ids: tuple[str, ...] = PILOT_VIDEO_IDS,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Write fine-grained chunks/chunks_v2.jsonl and reports/chunking_summary_v2.md.

    Leaves historical pilot chunks/chunks.jsonl and SQLite DB untouched.
    """
    docs = prepare_pilot_documents(base_dir, video_ids=video_ids)
    all_chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for doc in docs:
        for ch in chunk_document(doc, max_chars=max_chars, overlap_chars=overlap_chars):
            if ch["chunk_id"] not in seen_ids:
                all_chunks.append(ch)
                seen_ids.add(ch["chunk_id"])

    chunks_dir = base_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = chunks_dir / "chunks_v2.jsonl"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    by_video_type = Counter((c["video_id"], c["chunk_type"]) for c in all_chunks)
    total_est_tokens = sum(c["estimated_tokens"] for c in all_chunks)
    summary = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_version": "v2_fine_grained",
        "source_type": "gemini_video_analysis (NOT MarkItDown captions)",
        "markdown_docs_count": len(docs),
        "total_chunks": len(all_chunks),
        "total_estimated_tokens": total_est_tokens,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
    }

    lines = [
        "# Chunking Summary v2 — Fine-Grained Evidence Granularity",
        "",
        f"- **Generated at (UTC):** `{summary['generated_at']}`",
        "- **Output:** `chunks/chunks_v2.jsonl` (historical pilot `chunks/chunks.jsonl` preserved untouched)",
        f"- **Total chunks:** `{len(all_chunks)}` (`~{total_est_tokens}` est. tokens)",
        f"- **Config:** `max_chars={max_chars}`, `overlap_chars={overlap_chars}`",
        "",
        "## Counts by Video and Evidence Type",
        "",
        "| Video ID | Evidence Type | Count |",
        "|---|---|---:|",
    ]
    for (vid, ctype), cnt in sorted(by_video_type.items()):
        lines.append(f"| `{vid}` | `{ctype}` | {cnt} |")
    lines.extend(
        [
            "",
            "## Key Fixes vs. v1 Pilot",
            "",
            "- Every `frame_annotation` keeps its own exact `point_timestamp` (never merged into a multi-minute range).",
            "- Every `poi_evidence` observation keeps its own POI identity, flags, modality, and timestamp.",
            "- Every `practical_tip` is separated cleanly with `timestamp_available=false` when no timestamp exists.",
            "- Visual evidence (`is_visual_evidence=true`) and transcript evidence (`is_transcript_evidence=true`) are strictly separated.",
            "",
        ]
    )
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "chunking_summary_v2.md").write_text("\n".join(lines), encoding="utf-8")
    return all_chunks, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build fine-grained v2 chunks without overwriting v1 pilot DB")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)
    args = parser.parse_args(argv)
    base_dir = Path(__file__).resolve().parent.parent
    chunks, summary = build_pilot_chunks_v2(base_dir, max_chars=args.max_chars, overlap_chars=args.overlap_chars)
    print(
        f"Built v2 chunks: {len(chunks)} chunks (~{summary['total_estimated_tokens']} est. tokens) -> chunks/chunks_v2.jsonl"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
