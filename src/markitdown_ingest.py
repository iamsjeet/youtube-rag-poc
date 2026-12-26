"""Hardened batch MarkItDown YouTube transcript ingestion.

Preserves MarkItDown as the conversion engine while adding:
- Structured error classification (never blindly labeling every miss an IP block)
- Atomic writes for Markdown, per-video metadata JSON, and aggregate status JSON
- Exclusive run lock preventing duplicate simultaneous runs
- Bounded exponential backoff with jitter on genuinely transient errors only
- Honest language provenance (`selected_language="unknown"` unless proven)
- Standard secret-safe structured logging with run IDs
- Selective retry (`--retry-failed`) and resumable progress persistence
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from markitdown import MarkItDown

from src.config import load_config
from src.io_utils import atomic_write_json, atomic_write_text, file_lock
from src.logging_utils import get_logger, log_event, new_run_id, sanitize_message

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
HTML_BOILERPLATE_MARKERS = ("© 2026 google llc", "about press copyright", "terms privacy policy")
MIN_TRANSCRIPT_WORDS = 25

# Valid structured error/status categories
ERROR_CATEGORIES = {
    "success",
    "rate_limited",
    "temporarily_unavailable",
    "no_transcript_available",
    "language_track_unavailable",
    "empty_output",
    "invalid_transcript_output",
    "network_error",
    "permanent_error",
    "unknown_error",
}
TRANSIENT_CATEGORIES = {"rate_limited", "temporarily_unavailable", "network_error"}


def load_videos_csv(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def preferred_languages_for_row(row: dict[str, str]) -> list[str]:
    """Build language preference list from declared audio metadata."""
    declared = (row.get("declared_audio_language") or "").strip().lower()
    if declared.startswith("hi"):
        return ["hi", "hi-orig", "en-IN", "en"]
    if declared.startswith("en"):
        return ["en", "en-US", "en-GB", "en-orig", "hi"]
    return ["en", "hi"]


def classify_conversion_error(exc: Exception | None, raw_md: str = "") -> tuple[str, str]:
    """Classify conversion failure accurately using only observed exception/output evidence."""
    if exc is not None:
        msg = sanitize_message(f"{type(exc).__name__}: {exc}")
        lower = msg.lower()
        if any(
            tok in lower
            for tok in (
                "ipblocked",
                "requestblocked",
                "429",
                "too many requests",
                "rate limit",
                "blocking requests from your ip",
            )
        ):
            return "rate_limited", msg[:300]
        if any(tok in lower for tok in ("notranscriptfound", "no transcripts were found")):
            return "language_track_unavailable", msg[:300]
        if any(tok in lower for tok in ("transcriptsdisabled", "subtitles are disabled")):
            return "no_transcript_available", msg[:300]
        if any(
            tok in lower for tok in ("videounavailable", "private video", "removed", "invalidvideoid", "agerestricted")
        ):
            return "permanent_error", msg[:300]
        if any(tok in lower for tok in ("503", "502", "504", "temporarily unavailable", "service unavailable")):
            return "temporarily_unavailable", msg[:300]
        if any(
            tok in lower for tok in ("timeout", "connectionerror", "dns", "getaddrinfo", "reset by peer", "network")
        ):
            return "network_error", msg[:300]
        return "unknown_error", msg[:300]

    if not raw_md or not raw_md.strip():
        return "empty_output", "MarkItDown returned empty content"
    lower = raw_md.lower()
    if any(m in lower for m in HTML_BOILERPLATE_MARKERS) and "### transcript" not in lower:
        return "invalid_transcript_output", "Output contained HTML boilerplate without transcript section"
    if "### transcript" not in lower:
        return "invalid_transcript_output", "Output lacked a '### Transcript' section (metadata/description only)"
    return "no_transcript_available", "Transcript section empty or too short (<25 words)"


def extract_transcript_section(raw_md: str) -> tuple[str, bool]:
    """Return (transcript_text, is_genuine_transcript) from MarkItDown output."""
    if not raw_md or not raw_md.strip():
        return "", False
    lower = raw_md.lower()
    if any(marker in lower for marker in HTML_BOILERPLATE_MARKERS) and "### transcript" not in lower:
        return "", False

    match = re.search(r"###\s+Transcript\s*\r?\n+(.*)", raw_md, re.DOTALL | re.IGNORECASE)
    if not match:
        return "", False
    body = match.group(1).strip()
    next_hdr = re.search(r"\r?\n###\s+", body)
    if next_hdr:
        body = body[: next_hdr.start()].strip()
    if len(body.split()) < MIN_TRANSCRIPT_WORDS:
        return "", False
    return body, True


def format_structured_markdown(
    row: dict[str, str],
    transcript_body: str,
    requested_langs: list[str],
    fetched_at: str,
) -> str:
    """Format verified transcript text into consistent Markdown without fabricating timestamps or track claims."""
    vid = row["video_id"]
    url = row.get("canonical_url") or f"https://www.youtube.com/watch?v={vid}"
    title = row.get("title") or vid
    channel = row.get("channel_name") or "unknown"
    declared_lang = row.get("declared_audio_language") or "undeclared"
    has_dev = bool(DEVANAGARI_RE.search(transcript_body))
    script_note = "contains Devanagari Hindi" if has_dev else "Latin/English script"

    return "\n".join(
        [
            f"# {title}",
            "",
            f"- **Video ID:** `{vid}`",
            f"- **Video URL:** {url}",
            f"- **Channel:** {channel}",
            f"- **Declared Audio Language:** `{declared_lang}`",
            f"- **Requested Track Preference:** `{', '.join(requested_langs)}`",
            "- **Selected Track Language:** `unknown` *(MarkItDown YouTubeConverter does not expose selected track metadata)*",
            f"- **Detected Script:** {script_note}",
            "- **Source Type:** `markitdown_markdown`",
            "- **Timestamps Available:** `False` *(MarkItDown YouTubeConverter drops per-segment timestamps)*",
            f"- **Fetched At (UTC):** `{fetched_at}`",
            "",
            "## Transcript",
            "",
            transcript_body,
            "",
        ]
    )


def _compute_next_retry_iso(category: str, attempt: int) -> str | None:
    if category not in TRANSIENT_CATEGORIES:
        return None
    wait_minutes = 60 if category == "rate_limited" else min(30, 2**attempt)
    return (datetime.now(tz=timezone.utc) + timedelta(minutes=wait_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_markitdown_batch(
    base_dir: Path,
    video_ids: list[str] | None = None,
    limit: int | None = None,
    force: bool = False,
    retry_failed: bool = False,
    sleep_seconds: float | None = None,
    max_retries: int = 2,
    converter_fn: Callable[[str, list[str]], str] | None = None,
) -> dict[str, Any]:
    """Run resumable, atomic MarkItDown batch ingestion protected by an exclusive lock."""
    cfg = load_config(base_dir)
    logger = get_logger("markitdown_ingest", cfg.log_level)
    run_id = new_run_id("md")
    pacing = cfg.ingestion_pacing_seconds if sleep_seconds is None else max(0.0, sleep_seconds)

    rows = load_videos_csv(base_dir / "metadata" / "videos.csv")
    by_id = {r["video_id"]: r for r in rows}

    out_dir = base_dir / "transcripts" / "markitdown"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = base_dir / "reports" / "markitdown_ingestion_status.json"
    lock_path = base_dir / "reports" / ".markitdown_ingest.lock"

    with file_lock(lock_path, timeout_seconds=10.0):
        existing_status: dict[str, dict[str, Any]] = {}
        if status_path.exists():
            try:
                prev = json.loads(status_path.read_text(encoding="utf-8"))
                existing_status = prev.get("videos") or {}
            except Exception:
                existing_status = {}

        if video_ids:
            selected = [by_id[vid] for vid in video_ids if vid in by_id]
        elif retry_failed:
            selected = [
                by_id[vid] for vid, info in existing_status.items() if vid in by_id and info.get("status") != "success"
            ]
        else:
            selected = rows

        if limit is not None:
            selected = selected[:limit]

        md_instance = None
        if converter_fn is None:
            md_instance = MarkItDown()

            def _default_convert(url: str, langs: list[str]) -> str:
                return md_instance.convert(url, youtube_transcript_languages=langs).text_content or ""

            convert = _default_convert
        else:
            convert = converter_fn

        run_success = 0
        run_skipped = 0
        run_failed = 0

        for idx, row in enumerate(selected, start=1):
            vid = str(row.get("video_id") or "").strip()
            url = str(row.get("canonical_url") or f"https://www.youtube.com/watch?v={vid}").strip()
            md_path = out_dir / f"{vid}.md"
            meta_path = out_dir / f"{vid}_metadata.json"

            if not VIDEO_ID_RE.fullmatch(vid):
                entry = {
                    "video_id": vid,
                    "url": url,
                    "status": "failed",
                    "error_category": "permanent_error",
                    "error_reason": "Invalid YouTube video ID format",
                    "attempt_count": 0,
                    "requested_languages": [],
                    "selected_language": "unknown",
                    "word_count": 0,
                    "has_devanagari": False,
                    "timestamps_available": False,
                    "processing_duration_seconds": 0.0,
                    "last_attempt_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "next_eligible_retry_at": None,
                }
                existing_status[vid] = entry
                run_failed += 1
                continue

            prev_entry = existing_status.get(vid, {})
            if not force and prev_entry.get("status") == "success" and md_path.exists():
                run_skipped += 1
                log_event(logger, "source_skipped", run_id, video_id=vid, reason="already_succeeded")
                continue

            req_langs = preferred_languages_for_row(row)
            prev_attempts = int(prev_entry.get("attempt_count", 0))
            log_event(logger, "conversion_started", run_id, video_id=vid, index=f"{idx}/{len(selected)}")

            t0 = time.perf_counter()
            now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            final_entry: dict[str, Any] | None = None

            for attempt in range(1, max_retries + 2):
                try:
                    raw_md = convert(url, req_langs)
                    body, ok = extract_transcript_section(raw_md)
                    elapsed = round(time.perf_counter() - t0, 2)
                    if not ok:
                        cat, reason = classify_conversion_error(None, raw_md)
                        final_entry = {
                            "video_id": vid,
                            "url": url,
                            "title": row.get("title", ""),
                            "channel_name": row.get("channel_name", ""),
                            "declared_audio_language": row.get("declared_audio_language", ""),
                            "requested_languages": req_langs,
                            "selected_language": "unknown",
                            "status": "failed",
                            "error_category": cat,
                            "error_reason": reason,
                            "attempt_count": prev_attempts + attempt,
                            "word_count": 0,
                            "has_devanagari": False,
                            "timestamps_available": False,
                            "transcript_file_path": None,
                            "processing_duration_seconds": elapsed,
                            "last_attempt_at": now_iso,
                            "next_eligible_retry_at": _compute_next_retry_iso(cat, attempt),
                        }
                        if cat in TRANSIENT_CATEGORIES and attempt <= max_retries:
                            delay = min(
                                cfg.retry_max_delay_seconds, cfg.retry_base_delay_seconds * (2 ** (attempt - 1))
                            )
                            delay += random.uniform(0.0, 1.5)
                            log_event(
                                logger, "conversion_retry", run_id, video_id=vid, category=cat, delay_s=round(delay, 2)
                            )
                            time.sleep(delay)
                            continue
                        break

                    words = len(body.split())
                    has_dev = bool(DEVANAGARI_RE.search(body))
                    formatted = format_structured_markdown(row, body, req_langs, now_iso)
                    atomic_write_text(md_path, formatted)
                    final_entry = {
                        "video_id": vid,
                        "url": url,
                        "title": row.get("title", ""),
                        "channel_name": row.get("channel_name", ""),
                        "declared_audio_language": row.get("declared_audio_language", ""),
                        "requested_languages": req_langs,
                        "selected_language": "unknown",
                        "status": "success",
                        "error_category": "success",
                        "error_reason": None,
                        "attempt_count": prev_attempts + attempt,
                        "word_count": words,
                        "has_devanagari": has_dev,
                        "timestamps_available": False,
                        "transcript_file_path": str(md_path.as_posix()),
                        "processing_duration_seconds": elapsed,
                        "last_attempt_at": now_iso,
                        "next_eligible_retry_at": None,
                    }
                    break
                except Exception as exc:
                    elapsed = round(time.perf_counter() - t0, 2)
                    cat, reason = classify_conversion_error(exc)
                    final_entry = {
                        "video_id": vid,
                        "url": url,
                        "title": row.get("title", ""),
                        "channel_name": row.get("channel_name", ""),
                        "declared_audio_language": row.get("declared_audio_language", ""),
                        "requested_languages": req_langs,
                        "selected_language": "unknown",
                        "status": "failed",
                        "error_category": cat,
                        "error_reason": reason,
                        "attempt_count": prev_attempts + attempt,
                        "word_count": 0,
                        "has_devanagari": False,
                        "timestamps_available": False,
                        "transcript_file_path": None,
                        "processing_duration_seconds": elapsed,
                        "last_attempt_at": now_iso,
                        "next_eligible_retry_at": _compute_next_retry_iso(cat, attempt),
                    }
                    if cat in TRANSIENT_CATEGORIES and attempt <= max_retries:
                        delay = min(cfg.retry_max_delay_seconds, cfg.retry_base_delay_seconds * (2 ** (attempt - 1)))
                        delay += random.uniform(0.0, 1.5)
                        log_event(
                            logger, "conversion_retry", run_id, video_id=vid, category=cat, delay_s=round(delay, 2)
                        )
                        time.sleep(delay)
                        continue
                    break

            assert final_entry is not None
            existing_status[vid] = final_entry
            atomic_write_json(meta_path, final_entry)
            if final_entry["status"] == "success":
                run_success += 1
                log_event(
                    logger,
                    "conversion_completed",
                    run_id,
                    video_id=vid,
                    words=final_entry["word_count"],
                    duration_s=final_entry["processing_duration_seconds"],
                )
            else:
                run_failed += 1
                log_event(logger, "conversion_failed", run_id, video_id=vid, category=final_entry["error_category"])

            atomic_write_json(
                status_path,
                {
                    "updated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "run_id": run_id,
                    "total_tracked": len(existing_status),
                    "total_succeeded": sum(1 for v in existing_status.values() if v.get("status") == "success"),
                    "total_failed": sum(1 for v in existing_status.values() if v.get("status") != "success"),
                    "videos": existing_status,
                },
            )
            if pacing > 0 and idx < len(selected):
                time.sleep(pacing)

        final_payload = {
            "updated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_id": run_id,
            "run_succeeded": run_success,
            "run_skipped": run_skipped,
            "run_failed": run_failed,
            "total_tracked": len(existing_status),
            "total_succeeded": sum(1 for v in existing_status.values() if v.get("status") == "success"),
            "total_failed": sum(1 for v in existing_status.values() if v.get("status") != "success"),
            "videos": existing_status,
        }
        atomic_write_json(status_path, final_payload)
        return final_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hardened MarkItDown YouTube transcript ingestion")
    parser.add_argument("--video-ids", nargs="*", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sleep", type=float, default=None)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent.parent
    ids = None if (args.all or args.retry_failed) else (args.video_ids or None)
    summary = run_markitdown_batch(
        base_dir,
        video_ids=ids,
        limit=args.limit,
        force=args.force,
        retry_failed=args.retry_failed,
        sleep_seconds=args.sleep,
        max_retries=args.max_retries,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "videos"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
