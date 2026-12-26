"""Reusable, incremental 50-video ingestion entry point for YouTube Travel RAG POC.

Discovers usable sources per video from the authoritative metadata/videos.csv
manifest (Gemini analysis JSON and/or authorized local SRT/VTT/TXT/MarkItDown MD),
never fabricates missing transcripts, never touches the existing pilot DB during
--dry-run, and performs incremental per-source ingestion with SHA-256 content
hashing and embedding cache reuse.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.chunker import chunk_document
from src.config import load_config, require_gemini_api_key
from src.embedder import embed_chunks_resumable
from src.io_utils import atomic_write_json, atomic_write_text, file_lock
from src.logging_utils import get_logger, log_event, new_run_id
from src.markdown_adapter import (
    PreparedDocument,
    _load_validation_map,
    adapt_caption_file,
    adapt_gemini_analysis_json,
    adapt_markitdown_markdown,
    load_channel_map,
)
from src.smoke_test_transcripts import discover_usable_local_transcripts
from src.vector_store import open_vector_store

INGESTION_LOCK_FILENAME = ".ingest_run.lock"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ingestion_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        return json.loads(ledger_path.read_text(encoding="utf-8"))
    return {"schema_version": "1.0", "updated_at": None, "sources": {}}


def save_ingestion_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    ledger["updated_at"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_write_json(ledger_path, ledger)


def _load_manifest_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Local video manifest not found: {csv_path.name}. "
            "Copy metadata/videos.example.csv to metadata/videos.csv (see metadata/README.md) "
            "or generate it locally with `python -m src.metadata_enrichment`."
        )
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _existing_pilot_ingested_videos(base_dir: Path) -> set[str]:
    """Read-only check of which videos already exist in the historical pilot SQLite DB."""
    try:
        store = open_vector_store(base_dir / "vector_db", read_only=True)
        if store.count() == 0:
            return set()
        import sqlite3

        with sqlite3.connect(f"file:{store.db_path}?mode=ro", uri=True) as conn:
            vids: set[str] = set()
            for (meta_raw,) in conn.execute("SELECT metadata_json FROM chunks").fetchall():
                vid = json.loads(meta_raw).get("video_id")
                if vid:
                    vids.add(vid)
            return vids
    except Exception:
        return set()


def _load_gemini_job_failures(base_dir: Path) -> dict[str, dict[str, Any]]:
    lp = base_dir / "transcripts" / "gemini" / "job_ledger.json"
    if not lp.exists():
        return {}
    data = json.loads(lp.read_text(encoding="utf-8"))
    return data.get("jobs") or {}


def discover_sources_for_all_videos(base_dir: Path) -> dict[str, Any]:
    """Inventory all 50 videos from metadata/videos.csv without modifying any vector DB."""
    rows = _load_manifest_rows(base_dir / "metadata" / "videos.csv")
    channel_map = load_channel_map(base_dir / "metadata" / "videos.csv")
    val_map = _load_validation_map(base_dir / "reports" / "evidence_validation.json")
    ing_ledger = load_ingestion_ledger(base_dir / "metadata" / "ingestion_ledger.json")
    already_in_pilot_db = _existing_pilot_ingested_videos(base_dir)
    gem_jobs = _load_gemini_job_failures(base_dir)
    emb_manifest_path = base_dir / "chunks" / "embedding_manifest.json"
    has_emb_manifest = emb_manifest_path.exists()
    emb_chunk_prefixes: set[str] = set()
    if has_emb_manifest:
        em = json.loads(emb_manifest_path.read_text(encoding="utf-8"))
        for entry in (em.get("embeddings") or {}).values():
            cid = str(entry.get("chunk_id") or "")
            if len(cid) >= 11:
                emb_chunk_prefixes.add(cid[:11])

    inventory: list[dict[str, Any]] = []
    for row in rows:
        vid = row["video_id"].strip()
        sources_found: list[dict[str, Any]] = []
        blockers: list[str] = []

        # 1. Check Gemini analysis JSON
        gem_json = base_dir / "transcripts" / "gemini" / f"{vid}_analysis.json"
        if gem_json.exists():
            try:
                doc = adapt_gemini_analysis_json(
                    gem_json, channel_info=channel_map.get(vid), validation_info=val_map.get(vid)
                )
                if doc.processing_status == "ready" and doc.sections:
                    sources_found.append(
                        {
                            "source_id": doc.source_id,
                            "source_type": doc.source_type,
                            "path": str(gem_json.as_posix()),
                            "filename": gem_json.name,
                            "language": doc.primary_language,
                            "caption_origin": doc.caption_origin,
                            "track_type": doc.track_type,
                            "section_count": len(doc.sections),
                            "usable": True,
                        }
                    )
                else:
                    blockers.append(f"gemini_json_empty:{gem_json.name}")
            except Exception as exc:
                blockers.append(f"gemini_json_invalid:{type(exc).__name__}")
        elif vid in gem_jobs and gem_jobs[vid].get("status") != "success":
            blockers.append(f"gemini_{gem_jobs[vid].get('error_code') or gem_jobs[vid].get('status')}")

        # 2. Check genuine local captions / MarkItDown Markdown
        local_check = discover_usable_local_transcripts(vid, base_dir, channel_info=channel_map.get(vid))
        for uf in local_check["usable_files"]:
            sources_found.append(
                {
                    "source_id": f"{vid}__{uf['source_type']}",
                    "source_type": uf["source_type"],
                    "path": uf["path"],
                    "filename": uf["filename"],
                    "language": uf["language"],
                    "caption_origin": uf["caption_origin"],
                    "track_type": uf["track_type"],
                    "section_count": uf["segment_count"],
                    "usable": True,
                }
            )
        if not local_check["usable_files"] and local_check["rejected_files"]:
            reasons = sorted({r.get("processing_status") or "rejected" for r in local_check["rejected_files"]})
            blockers.append(f"local_files_unusable:{','.join(reasons)}")

        has_gemini = any(s["source_type"] == "gemini_video_analysis" for s in sources_found)
        has_local = any(s["source_type"] != "gemini_video_analysis" for s in sources_found)
        usable = len(sources_found) > 0
        already_ingested = (vid in already_in_pilot_db) or any(
            v.get("video_id") == vid and v.get("vector_store_status") == "ingested"
            for v in (ing_ledger.get("sources") or {}).values()
        )
        emb_status = "embedded_pilot" if vid in emb_chunk_prefixes else "not_embedded"

        if usable and already_ingested:
            eligibility = "already_ingested"
        elif usable:
            eligibility = "eligible"
        elif blockers:
            eligibility = "blocked"
        else:
            eligibility = "no_source"

        inventory.append(
            {
                "video_id": vid,
                "video_url": row.get("canonical_url", ""),
                "title": row.get("title", ""),
                "creator": row.get("channel_name", ""),
                "declared_language": row.get("declared_audio_language") or "undeclared",
                "manual_captions_meta": row.get("manual_caption_languages", ""),
                "auto_captions_count": row.get("auto_caption_languages_count", "0"),
                "available_source_files": "|".join(s["filename"] for s in sources_found),
                "source_types": "|".join(sorted({s["source_type"] for s in sources_found})),
                "has_gemini_analysis": has_gemini,
                "has_local_caption": has_local,
                "usable_evidence_available": usable,
                "existing_processing_status": "processed"
                if already_ingested
                else ("failed" if any("gemini_" in b for b in blockers) else "pending"),
                "existing_embedding_status": emb_status,
                "eligibility": eligibility,
                "blocker_reason": "; ".join(blockers),
                "sources": sources_found,
            }
        )

    summary = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_videos": len(inventory),
        "with_usable_source": sum(1 for r in inventory if r["usable_evidence_available"]),
        "only_gemini_analysis": sum(1 for r in inventory if r["has_gemini_analysis"] and not r["has_local_caption"]),
        "only_local_captions": sum(1 for r in inventory if r["has_local_caption"] and not r["has_gemini_analysis"]),
        "both_source_types": sum(1 for r in inventory if r["has_gemini_analysis"] and r["has_local_caption"]),
        "no_usable_source": sum(1 for r in inventory if not r["usable_evidence_available"]),
        "already_ingested": sum(1 for r in inventory if r["eligibility"] == "already_ingested"),
        "eligible_not_ingested": sum(1 for r in inventory if r["eligibility"] == "eligible"),
        "blocked": sum(1 for r in inventory if r["eligibility"] == "blocked"),
    }
    return {"summary": summary, "videos": inventory}


def write_inventory_reports(inv: dict[str, Any], base_dir: Path) -> None:
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = inv["summary"]
    videos = inv["videos"]

    atomic_write_json(reports_dir / "source_inventory.json", inv)

    csv_fields = [
        "video_id",
        "video_url",
        "title",
        "creator",
        "declared_language",
        "manual_captions_meta",
        "auto_captions_count",
        "available_source_files",
        "source_types",
        "usable_evidence_available",
        "existing_processing_status",
        "existing_embedding_status",
        "eligibility",
        "blocker_reason",
    ]
    with (reports_dir / "source_inventory.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in videos:
            w.writerow({k: r.get(k, "") for k in csv_fields})

    lines = [
        "# 50-Video Source Inventory Report (Dry Run)",
        "",
        f"- **Generated at (UTC):** `{summary['generated_at']}`",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Total videos in manifest | {summary['total_videos']} |",
        f"| Videos with ≥1 usable source | {summary['with_usable_source']} |",
        f"| Only Gemini analysis JSON | {summary['only_gemini_analysis']} |",
        f"| Only local captions / MarkItDown MD | {summary['only_local_captions']} |",
        f"| Both source types | {summary['both_source_types']} |",
        f"| No usable source yet | {summary['no_usable_source']} |",
        f"| Already ingested (pilot DB) | {summary['already_ingested']} |",
        f"| Eligible, not yet ingested | {summary['eligible_not_ingested']} |",
        f"| Blocked by failure / unusable file | {summary['blocked']} |",
        "",
        "## Per-Video Inventory",
        "",
        "| Video ID | Creator | Declared Lang | Manual Captions | Source Types | Eligibility | Blocker / Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in videos:
        has_man = "yes" if r["manual_captions_meta"] else "no"
        lines.append(
            f"| `{r['video_id']}` | {r['creator']} | `{r['declared_language']}` | {has_man} | "
            f"`{r['source_types'] or '-'}` | `{r['eligibility']}` | {r['blocker_reason'] or '-'} |"
        )
    atomic_write_text(reports_dir / "source_inventory.md", "\n".join(lines) + "\n")


def ingest_selected_sources(
    base_dir: Path,
    video_ids: list[str] | None = None,
    all_available: bool = False,
    source_type_filter: str = "all",
    force: bool = False,
    skip_existing: bool = True,
    client: Any | None = None,
    store: Any | None = None,
    collection_name: str | None = None,
    lock_timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Incrementally ingest selected usable sources under a global local run lock.

    Concurrency guarantee (single-host local backend):
    - Acquires `metadata/.ingest_run.lock` (token-owned, stale-recovery guarded)
      around the full ledger read -> chunk -> embed -> transactional DB replace
      -> atomic ledger save cycle so concurrent ingestion runs serialize cleanly
      and never overwrite each other's `metadata/ingestion_ledger.json` updates.
    - `embed_chunks_resumable()` retains its independent embedding manifest lock.
    - Read-only `--dry-run` / `discover_sources_for_all_videos()` never acquires this lock.
    """
    cfg = load_config(base_dir)
    logger = get_logger("ingest", cfg.log_level)
    run_id = new_run_id("ing")
    emb_model = cfg.embedding_model
    emb_dim = cfg.embedding_dim
    eff_collection = collection_name or cfg.collection_name
    lock_path = base_dir / "metadata" / INGESTION_LOCK_FILENAME

    with file_lock(lock_path, timeout_seconds=lock_timeout_seconds, recover_stale=True):
        inv = discover_sources_for_all_videos(base_dir)
        channel_map = load_channel_map(base_dir / "metadata" / "videos.csv")
        val_map = _load_validation_map(base_dir / "reports" / "evidence_validation.json")
        ledger_path = base_dir / "metadata" / "ingestion_ledger.json"
        ledger = load_ingestion_ledger(ledger_path)
        manifest_path = base_dir / "chunks" / "embedding_manifest.json"

        target_set = set(video_ids or [])
        selected_entries: list[dict[str, Any]] = []
        for entry in inv["videos"]:
            if all_available and entry["usable_evidence_available"]:
                selected_entries.append(entry)
            elif entry["video_id"] in target_set:
                selected_entries.append(entry)

        if not selected_entries:
            return {"run_id": run_id, "processed_sources": 0, "skipped_sources": 0, "chunks_upserted": 0}

        if store is None:
            store = open_vector_store(
                cfg.resolved_vector_db_dir,
                collection_name=eff_collection,
                expected_dim=emb_dim,
                model_name=emb_model,
                prefer_backend=cfg.vector_backend,
                task_config=cfg.embedding_task_config,
                busy_timeout_ms=cfg.sqlite_busy_timeout_ms,
            )

        processed = 0
        skipped = 0
        upserted_total = 0

        for entry in selected_entries:
            vid = entry["video_id"]
            for src_info in entry["sources"]:
                stype = src_info["source_type"]
                if source_type_filter != "all" and stype != source_type_filter:
                    continue
                src_path = Path(src_info["path"])
                src_hash = _file_sha256(src_path)

                if stype == "gemini_video_analysis":
                    doc: PreparedDocument = adapt_gemini_analysis_json(
                        src_path, channel_info=channel_map.get(vid), validation_info=val_map.get(vid)
                    )
                elif stype == "markitdown_markdown":
                    doc = adapt_markitdown_markdown(src_path, video_id=vid, channel_info=channel_map.get(vid))
                else:
                    doc = adapt_caption_file(src_path, video_id=vid, channel_info=channel_map.get(vid))

                if doc.processing_status != "ready":
                    continue

                prev = ledger["sources"].get(doc.source_id, {})
                if (
                    skip_existing
                    and not force
                    and prev.get("source_hash") == src_hash
                    and prev.get("vector_store_status") == "ingested"
                ):
                    skipped += 1
                    log_event(logger, "source_skipped", run_id, video_id=vid, source_id=doc.source_id)
                    continue

                chunks = chunk_document(
                    doc,
                    max_chars=cfg.chunk_max_chars,
                    overlap_chars=cfg.chunk_overlap_chars,
                    embedding_config_version=cfg.embedding_config_version(),
                )
                if client is None:
                    api_key = require_gemini_api_key(base_dir)
                    from google import genai
                    from google.genai import types

                    client = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(timeout=cfg.api_timeout_ms),
                    )

                vectors, stats = embed_chunks_resumable(
                    chunks,
                    manifest_path,
                    client,
                    model_id=emb_model,
                    dim=emb_dim,
                    sleep_seconds=cfg.embedding_pacing_seconds,
                    task_config=cfg.embedding_task_config,
                    template_version=cfg.embedding_template_version,
                    max_retries=cfg.max_retries,
                    base_delay=cfg.retry_base_delay_seconds,
                    max_delay=cfg.retry_max_delay_seconds,
                    timeout_seconds=cfg.api_timeout_seconds,
                )

                # Transactional atomic replacement for THIS source only (never loses old data on error!)
                rep_stats = store.replace_source_atomic(doc.source_id, chunks, vectors, require_atomic=False)
                upserted_total += rep_stats["upserted"]
                processed += 1
                log_event(
                    logger,
                    "source_ingested",
                    run_id,
                    video_id=vid,
                    source_id=doc.source_id,
                    deleted=rep_stats["deleted"],
                    upserted=rep_stats["upserted"],
                    api_calls=stats["api_calls_this_run"],
                    cache_hits=stats["cache_hits"],
                )

                ledger["sources"][doc.source_id] = {
                    "video_id": vid,
                    "source_id": doc.source_id,
                    "source_hash": src_hash,
                    "source_type": stype,
                    "embedding_config_version": cfg.embedding_config_version(),
                    "chunk_schema_version": cfg.chunk_schema_version,
                    "prepared_status": doc.processing_status,
                    "chunk_count": len(chunks),
                    "embedding_count": len(vectors),
                    "api_calls_last_run": stats["api_calls_this_run"],
                    "cache_hits_last_run": stats["cache_hits"],
                    "vector_store_status": "ingested",
                    "last_run_id": run_id,
                    "last_processed_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "error": None,
                }
                save_ingestion_ledger(ledger_path, ledger)

        return {
            "run_id": run_id,
            "processed_sources": processed,
            "skipped_sources": skipped,
            "chunks_upserted": upserted_total,
            "vector_store_backend": store.backend_name,
            "vector_store_path": store.storage_path,
            "embedding_config_version": cfg.embedding_config_version(),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Incremental 50-video YouTube RAG ingestion CLI")
    parser.add_argument("--dry-run", action="store_true", help="Inventory all 50 videos without modifying any DB")
    parser.add_argument("--video-id", type=str, default=None, help="Ingest a single video ID")
    parser.add_argument("--video-ids", nargs="*", default=None, help="Ingest a list of video IDs")
    parser.add_argument("--all-available", action="store_true", help="Ingest every video with a usable source")
    parser.add_argument("--source-type", type=str, default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--report", action="store_true", help="Write source inventory reports")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent.parent
    if args.dry_run or args.report or (not args.video_id and not args.video_ids and not args.all_available):
        inv = discover_sources_for_all_videos(base_dir)
        write_inventory_reports(inv, base_dir)
        print(json.dumps(inv["summary"], indent=2))
        if args.dry_run or (not args.video_id and not args.video_ids and not args.all_available):
            return 0

    ids = [args.video_id] if args.video_id else (args.video_ids or None)
    summary = ingest_selected_sources(
        base_dir,
        video_ids=ids,
        all_available=args.all_available,
        source_type_filter=args.source_type,
        force=args.force,
        skip_existing=args.skip_existing,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
