"""Five-video POC comparing MarkItDown (local captions) vs Gemini Interactions API.

Isolated inside youtube-rag-poc/. Never modifies either Tripzy repository.
Never invokes MarkItDown's YouTube URL converter or youtube-transcript-api.
Never fabricates transcripts, timestamps, token usage, or API results.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from markitdown import MarkItDown

from src.smoke_test_transcripts import (
    SELECTED_VIDEO_IDS,
    parse_caption_file_segments,
)

DEFAULT_GEMINI_MODEL = "gemini-helium"
JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
PRICING_NOTE = (
    "YouTube URL video input is documented as preview/no-charge in the current "
    "official docs (pricing and rate limits may change). General gemini-helium "
    "token rates reported externally are $1.50/1M input and $7.50/1M output "
    "(including thinking tokens). Costs are NOT invented when usage metadata is absent."
)


def load_selected_videos(
    csv_path: Path,
    only_video_id: str | None = None,
) -> list[dict[str, Any]]:
    """Load the 5 selected video rows (or a single selected ID) from metadata/videos.csv."""
    by_id: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vid = row.get("video_id", "")
            if vid in SELECTED_VIDEO_IDS:
                by_id[vid] = row

    if only_video_id:
        if only_video_id not in by_id:
            raise KeyError(f"Requested video ID is not in selected five-video set: {only_video_id}")
        return [by_id[only_video_id]]

    ordered: list[dict[str, Any]] = []
    for vid in SELECTED_VIDEO_IDS:
        if vid not in by_id:
            raise KeyError(f"Selected video ID missing from metadata CSV: {vid}")
        ordered.append(by_id[vid])
    return ordered


def build_gemini_prompt(video_row: dict[str, Any]) -> str:
    """Build the single-video structured extraction prompt for Gemini Interactions API."""
    video_id = video_row["video_id"]
    video_url = video_row["canonical_url"]
    video_title = video_row.get("title", "")
    escaped_title = video_title.replace('"', '\\"')
    declared_lang = video_row.get("declared_audio_language", "unknown")

    # Keep instructions crisp so gemini-helium agentic video processing finishes reliably
    # on 15-35 minute YouTube videos without exhausting decode/tool budgets.
    return f"""Analyze this public YouTube travel video using the actual audio and visual footage.
Reference metadata (verify against audio/video):
- video_id: {video_id}
- video_url: {video_url}
- video_title: {video_title}
- declared_audio_language: {declared_lang}

Return ONLY valid JSON matching the schema below. Do not invent facts, costs, or timestamps.
Use null for unknown fields and empty arrays when nothing is mentioned/visible.

Rules:
- Transcript (`ai_generated_transcript`): faithful spoken passages grouped by topic/scene (approx 10-25 segments covering the whole video). Hindi MUST be in Devanagari. English stays English. Preserve Hindi-English code-switching (Hinglish) without silent translation. Include start_timestamp/end_timestamp (MM:SS) when reliably observable, else null. Flag uncertain words/names in `uncertainties`.
- Travel summary & POIs: extract destinations, state/district/locality if stated, POIs, routes, activities, accommodations, food, transport, explicit costs, best season/weather, practical tips/warnings.
- Frame annotations: include 8-15 representative scene transitions/key frames (do NOT emit one per second). Distinguish `spoken` vs `visually_inferred` place names; never claim exact location from visual similarity alone.

JSON schema:
{{
  "video_id": "{video_id}",
  "video_url": "{video_url}",
  "video_title": "{escaped_title}",
  "primary_language": "hi | en | mixed | unknown",
  "language_segments": [{{"start_timestamp": null, "end_timestamp": null, "language": "hi", "notes": null}}],
  "transcript_type": "ai_generated_transcript",
  "transcript": [{{"start_timestamp": null, "end_timestamp": null, "text": "TRANSCRIPT_TEXT", "language": "hi", "confidence": null}}],
  "travel_summary": {{
    "overview": null,
    "destinations": [],
    "pois_and_attractions": [],
    "travel_routes": [],
    "activities": [],
    "accommodations": [],
    "food_recommendations": [],
    "transport_info": [],
    "explicit_costs": [],
    "travel_durations": [],
    "best_season_and_weather": [],
    "practical_tips_and_warnings": []
  }},
  "destination_candidates": [],
  "poi_candidates": [{{
    "name": "POI_NAME",
    "location": null,
    "category": null,
    "activities": [],
    "travel_tips": [],
    "cost": null,
    "evidence": [{{"timestamp": null, "evidence_type": "audio | visual", "excerpt_or_description": "EVIDENCE"}}],
    "verification_status": "pending"
  }}],
  "travel_routes": [],
  "accommodations": [],
  "food_recommendations": [],
  "practical_tips": [],
  "frame_annotations": [{{
    "timestamp": null,
    "is_scene_transition": false,
    "scene_description": "SCENE_DESCRIPTION",
    "potential_place_name": null,
    "name_source": "spoken | visually_inferred | unknown",
    "confidence": null,
    "verification_status": "pending"
  }}],
  "uncertainties": [],
  "processing_metadata": {{"model": "MODEL_ID", "processing_status": "success"}}
}}"""


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON from Gemini output_text, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = JSON_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from Gemini, got {type(parsed).__name__}")
    return parsed


def extract_usage_dict(usage: Any) -> dict[str, Any] | None:
    """Extract real token and duration usage fields from Interactions API Usage object."""
    if usage is None:
        return None
    fields = (
        "total_input_tokens",
        "total_output_tokens",
        "total_thought_tokens",
        "total_tokens",
        "total_cached_tokens",
        "total_tool_use_tokens",
        "total_audio_seconds",
        "total_audio_video_seconds",
        "input_tokens_by_modality",
        "output_tokens_by_modality",
    )
    out: dict[str, Any] = {}
    for name in fields:
        val = getattr(usage, name, None)
        if val is not None:
            if isinstance(val, (str, int, float, bool)):
                out[name] = val
            elif hasattr(val, "model_dump"):
                out[name] = val.model_dump()
            elif isinstance(val, list):
                out[name] = [x.model_dump() if hasattr(x, "model_dump") else x for x in val]
            else:
                out[name] = str(val)
    return out or None


def run_approach_a_markitdown_local(
    videos: list[dict[str, Any]],
    base_dir: Path,
) -> list[dict[str, Any]]:
    """Process authorized local caption files (SRT/VTT/TXT) via MarkItDown."""
    licensed_root = base_dir / "input" / "licensed_captions"
    out_dir = base_dir / "transcripts" / "markitdown"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_converter = MarkItDown()
    now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    results: list[dict[str, Any]] = []
    for row in videos:
        vid = row["video_id"]
        vid_dir = licensed_root / vid
        caption_files = (
            sorted(p for p in vid_dir.iterdir() if p.is_file() and p.suffix.lower() in {".srt", ".vtt", ".txt"})
            if vid_dir.is_dir()
            else []
        )

        if not caption_files:
            meta = {
                "video_id": vid,
                "canonical_url": row.get("canonical_url"),
                "title": row.get("title"),
                "declared_audio_language": row.get("declared_audio_language"),
                "approach": "markitdown_local_captions",
                "status": "not_available",
                "reason": f"No local SRT/VTT/TXT caption files found under {vid_dir.as_posix()}",
                "youtube_url_converter_used": False,
                "youtube_transcript_api_used": False,
                "files_processed": [],
                "segment_count": 0,
                "timestamps_preserved": False,
                "processing_seconds": 0.0,
                "generated_at": now_iso,
            }
            (out_dir / f"{vid}_metadata.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            results.append(meta)
            continue

        t0 = time.perf_counter()
        sections = [
            f"# {row.get('title', vid)}",
            "",
            f"- **Video ID:** `{vid}`",
            "- **Source:** Authorized local caption file(s)",
            "",
        ]
        all_files_meta: list[dict[str, Any]] = []
        total_segments = 0
        any_timestamps = False

        for cfile in caption_files:
            stem = cfile.stem.lower()
            is_generated = "auto" in stem or "asr" in stem
            origin = (
                "translated" if "trans" in stem else ("auto_generated" if is_generated else "manual_or_unspecified")
            )
            lang_code = "unknown"
            for token in stem.split("."):
                if token in {"hi", "en", "en-in", "en-us", "de", "hi-orig", "en-orig"}:
                    lang_code = token

            segments = (
                parse_caption_file_segments(
                    cfile,
                    language_code=lang_code,
                    origin=origin,
                    is_generated=is_generated,
                )
                if cfile.suffix.lower() in {".srt", ".vtt"}
                else []
            )
            converted_text = (md_converter.convert(str(cfile)).text_content or "").strip()
            total_segments += len(segments)
            if segments:
                any_timestamps = True

            sections.extend(
                [
                    f"## Track: `{cfile.name}` (`{lang_code}`, `{origin}`)",
                    "",
                    converted_text,
                    "",
                ]
            )
            all_files_meta.append(
                {
                    "file": cfile.name,
                    "language_code": lang_code,
                    "origin": origin,
                    "is_generated": is_generated,
                    "segment_count": len(segments),
                    "segments": segments,
                }
            )

        elapsed = round(time.perf_counter() - t0, 4)
        (out_dir / f"{vid}.md").write_text("\n".join(sections), encoding="utf-8")
        meta = {
            "video_id": vid,
            "canonical_url": row.get("canonical_url"),
            "title": row.get("title"),
            "declared_audio_language": row.get("declared_audio_language"),
            "approach": "markitdown_local_captions",
            "status": "success",
            "youtube_url_converter_used": False,
            "youtube_transcript_api_used": False,
            "files_processed": all_files_meta,
            "segment_count": total_segments,
            "timestamps_preserved": any_timestamps,
            "processing_seconds": elapsed,
            "generated_at": now_iso,
        }
        (out_dir / f"{vid}_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(meta)

    return results


def _render_gemini_transcript_md(analysis: dict[str, Any]) -> str:
    lines = [
        f"# {analysis.get('video_title', analysis.get('video_id', ''))}",
        "",
        f"- **Video ID:** `{analysis.get('video_id')}`",
        f"- **Video URL:** {analysis.get('video_url')}",
        "- **Transcript Type:** `ai_generated_transcript` (NOT an independently verified verbatim transcript)",
        f"- **Primary Language:** `{analysis.get('primary_language', 'unknown')}`",
        f"- **Model:** `{analysis.get('processing_metadata', {}).get('model', 'unknown')}`",
        "",
        "## Transcript Segments",
        "",
    ]
    for seg in analysis.get("transcript") or []:
        start = seg.get("start_timestamp") or "null"
        end = seg.get("end_timestamp") or "null"
        lang = seg.get("language") or "unknown"
        text = seg.get("text") or ""
        lines.append(f"- **[{start} - {end}] (`{lang}`):** {text}")

    if analysis.get("uncertainties"):
        lines.extend(["", "## Uncertainties", ""])
        for item in analysis["uncertainties"]:
            lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def run_approach_b_gemini(
    videos: list[dict[str, Any]],
    base_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run direct YouTube URL video understanding via Gemini Interactions API."""
    load_dotenv(base_dir / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model_id = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    thinking_level = os.environ.get("GEMINI_THINKING_LEVEL", "minimal").strip() or "minimal"

    out_dir = base_dir / "transcripts" / "gemini"
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    if not api_key:
        now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for row in videos:
            vid = row["video_id"]
            failure = {
                "video_id": vid,
                "video_url": row.get("canonical_url"),
                "model": model_id,
                "api_surface": "interactions.create",
                "request_timestamp": now_iso,
                "status": "blocked_missing_api_key",
                "error_type": "MissingCredentials",
                "error_message": "GEMINI_API_KEY not found in youtube-rag-poc/.env or environment",
                "processing_seconds": 0.0,
                "usage": None,
                "cost_label": "not_run_no_api_key",
            }
            failures.append(failure)
            results.append(failure)
        return results, failures

    from google import genai

    client = genai.Client(api_key=api_key)
    max_poll_seconds = 900
    poll_interval_seconds = 10
    terminal_statuses = {"completed", "failed", "cancelled", "incomplete"}

    # Phase 1: submit videos (skip already-succeeded outputs when requested)
    skip_existing = os.environ.get("GEMINI_SKIP_EXISTING", "").strip().lower() in {"1", "true", "yes"}
    jobs: list[dict[str, Any]] = []
    for row in videos:
        vid = row["video_id"]
        video_url = row["canonical_url"]
        existing_analysis = out_dir / f"{vid}_analysis.json"
        if skip_existing and existing_analysis.exists():
            parsed = json.loads(existing_analysis.read_text(encoding="utf-8"))
            pm = parsed.get("processing_metadata") or {}
            usage_dict = pm.get("usage")
            results.append(
                {
                    "video_id": vid,
                    "video_url": video_url,
                    "model": pm.get("model", model_id),
                    "api_surface": pm.get("api_surface", "interactions.create (background=True, store=True)"),
                    "request_timestamp": pm.get("request_timestamp"),
                    "status": "success",
                    "error_type": None,
                    "error_message": None,
                    "processing_seconds": pm.get("processing_seconds", 0.0),
                    "usage": usage_dict,
                    "total_tokens": (usage_dict or {}).get("total_tokens"),
                    "cost_label": pm.get("cost_label", "preview_no_charge_check_billing"),
                    "primary_language": parsed.get("primary_language"),
                    "transcript_segments_count": len(parsed.get("transcript") or []),
                    "destinations_count": len(parsed.get("destination_candidates") or []),
                    "pois_count": len(parsed.get("poi_candidates") or []),
                    "frames_count": len(parsed.get("frame_annotations") or []),
                }
            )
            print(f"[{vid}] Reusing existing completed output.", flush=True)
            continue
        req_ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        t0 = time.perf_counter()
        try:
            prompt = build_gemini_prompt(row)
            interaction = client.interactions.create(
                model=model_id,
                input=[
                    {"type": "video", "uri": video_url},
                    {"type": "text", "text": prompt},
                ],
                generation_config={
                    "thinking_level": thinking_level,
                    "temperature": 0.1,
                },
                background=True,
                store=True,
            )
            interaction_id = getattr(interaction, "id", None)
            interaction_status = str(getattr(interaction, "status", None))
            print(
                f"[{vid}] Submitted background interaction id={interaction_id} "
                f"status={interaction_status} thinking_level={thinking_level}",
                flush=True,
            )
            jobs.append(
                {
                    "row": row,
                    "vid": vid,
                    "video_url": video_url,
                    "req_ts": req_ts,
                    "t0": t0,
                    "interaction": interaction,
                    "interaction_id": interaction_id,
                    "interaction_status": interaction_status,
                    "done": bool(not interaction_id or interaction_status in terminal_statuses),
                }
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            failure = {
                "video_id": vid,
                "video_url": video_url,
                "model": model_id,
                "api_surface": "interactions.create (background=True, store=True)",
                "request_timestamp": req_ts,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "processing_seconds": elapsed,
                "usage": None,
                "cost_label": "not_billed_or_unknown_failed",
            }
            print(f"[{vid}] Submit FAILED: {type(exc).__name__}: {exc}", flush=True)
            failures.append(failure)
            results.append(failure)

    # Phase 2: poll all active jobs together until terminal or timeout
    while any(not j["done"] for j in jobs):
        time.sleep(poll_interval_seconds)
        for j in jobs:
            if j["done"]:
                continue
            vid = j["vid"]
            elapsed_now = time.perf_counter() - j["t0"]
            if elapsed_now >= max_poll_seconds:
                j["done"] = True
                j["timeout_error"] = TimeoutError(
                    f"Background interaction {j['interaction_id']} timed out after {max_poll_seconds}s "
                    f"(last status={j['interaction_status']})"
                )
                print(f"[{vid}] TIMEOUT after {round(elapsed_now, 1)}s (status={j['interaction_status']})", flush=True)
                continue
            try:
                it = client.interactions.get(j["interaction_id"])
                j["interaction"] = it
                j["interaction_status"] = str(getattr(it, "status", None))
                print(
                    f"[{vid}] Poll {round(time.perf_counter() - j['t0'], 1)}s: status={j['interaction_status']}",
                    flush=True,
                )
                if j["interaction_status"] in terminal_statuses:
                    j["done"] = True
                    j["completed_elapsed"] = round(time.perf_counter() - j["t0"], 2)
            except Exception as poll_exc:
                print(f"[{vid}] Poll error ({type(poll_exc).__name__}): {poll_exc}", flush=True)

    # Phase 3: persist raw responses, parsed JSON/frames/transcript, and failures
    for j in jobs:
        vid = j["vid"]
        video_url = j["video_url"]
        req_ts = j["req_ts"]
        elapsed = j.get("completed_elapsed", round(time.perf_counter() - j["t0"], 2))
        if "timeout_error" in j:
            exc = j["timeout_error"]
            failure = {
                "video_id": vid,
                "video_url": video_url,
                "model": model_id,
                "api_surface": "interactions.create (background=True, store=True)",
                "interaction_id": j["interaction_id"],
                "request_timestamp": req_ts,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "processing_seconds": elapsed,
                "usage": None,
                "cost_label": "not_billed_or_unknown_failed",
            }
            failures.append(failure)
            results.append(failure)
            continue

        try:
            interaction = j["interaction"]
            interaction_id = j["interaction_id"]
            interaction_status = j["interaction_status"]
            raw_text = getattr(interaction, "output_text", None) or ""
            actual_model = getattr(interaction, "model", None) or model_id
            usage_dict = extract_usage_dict(getattr(interaction, "usage", None))
            errors_obj = getattr(interaction, "errors", None)

            (raw_dir / f"{vid}_raw_response.json").write_text(
                json.dumps(
                    {
                        "video_id": vid,
                        "video_url": video_url,
                        "requested_model": model_id,
                        "actual_model": actual_model,
                        "api_surface": "interactions.create (background=True, store=True)",
                        "thinking_level": thinking_level,
                        "interaction_id": interaction_id,
                        "interaction_status": interaction_status,
                        "errors": str(errors_obj) if errors_obj else None,
                        "request_timestamp": req_ts,
                        "processing_seconds": elapsed,
                        "usage": usage_dict,
                        "pricing_note": PRICING_NOTE,
                        "raw_text": raw_text,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            if interaction_status in {"failed", "cancelled"}:
                raise RuntimeError(f"Interaction ended with status={interaction_status}, errors={errors_obj}")
            if not raw_text.strip():
                raise ValueError(f"Interactions API returned empty output_text (status={interaction_status})")

            parsed = parse_json_response(raw_text)
            parsed.setdefault("processing_metadata", {})
            parsed["processing_metadata"].update(
                {
                    "model": actual_model,
                    "requested_model": model_id,
                    "api_surface": "interactions.create (background=True, store=True)",
                    "thinking_level": thinking_level,
                    "interaction_id": interaction_id,
                    "interaction_status": str(interaction_status),
                    "processing_status": "success",
                    "request_timestamp": req_ts,
                    "processing_seconds": elapsed,
                    "usage": usage_dict,
                    "cost_label": "preview_no_charge_check_billing",
                    "pricing_note": PRICING_NOTE,
                    "transcript_origin": "ai_generated_transcript",
                }
            )

            (out_dir / f"{vid}_analysis.json").write_text(
                json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_dir / f"{vid}_frames.json").write_text(
                json.dumps(
                    {
                        "video_id": vid,
                        "video_url": video_url,
                        "model": actual_model,
                        "interaction_id": interaction_id,
                        "frame_annotations": parsed.get("frame_annotations") or [],
                        "generated_at": req_ts,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            transcript_segments = parsed.get("transcript") or []
            if transcript_segments:
                (out_dir / f"{vid}_transcript.md").write_text(_render_gemini_transcript_md(parsed), encoding="utf-8")

            results.append(
                {
                    "video_id": vid,
                    "video_url": video_url,
                    "model": actual_model,
                    "api_surface": "interactions.create (background=True, store=True)",
                    "request_timestamp": req_ts,
                    "status": "success",
                    "error_type": None,
                    "error_message": None,
                    "processing_seconds": elapsed,
                    "usage": usage_dict,
                    "total_tokens": (usage_dict or {}).get("total_tokens"),
                    "cost_label": "preview_no_charge_check_billing",
                    "primary_language": parsed.get("primary_language"),
                    "transcript_segments_count": len(transcript_segments),
                    "destinations_count": len(parsed.get("destination_candidates") or []),
                    "pois_count": len(parsed.get("poi_candidates") or []),
                    "frames_count": len(parsed.get("frame_annotations") or []),
                }
            )
        except Exception as exc:
            failure = {
                "video_id": vid,
                "video_url": video_url,
                "model": model_id,
                "api_surface": "interactions.create (background=True, store=True)",
                "interaction_id": j["interaction_id"],
                "request_timestamp": req_ts,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "processing_seconds": elapsed,
                "usage": None,
                "cost_label": "not_billed_or_unknown_failed",
            }
            failures.append(failure)
            results.append(failure)

    return results, failures


def write_comparison_outputs(
    videos: list[dict[str, Any]],
    md_results: list[dict[str, Any]],
    gem_results: list[dict[str, Any]],
    gem_failures: list[dict[str, Any]],
    base_dir: Path,
) -> None:
    """Generate five_video_results.csv, gemini_failures.json, and five_video_comparison.md."""
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        genai_version = importlib.metadata.version("google-genai")
    except importlib.metadata.PackageNotFoundError:
        genai_version = "not_installed"
    try:
        markitdown_version = importlib.metadata.version("markitdown")
    except importlib.metadata.PackageNotFoundError:
        markitdown_version = "not_installed"

    (reports_dir / "gemini_failures.json").write_text(
        json.dumps(
            {
                "generated_at": now_iso,
                "failure_count": len(gem_failures),
                "failures": gem_failures,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    md_by_id = {r["video_id"]: r for r in md_results}
    gem_by_id = {r["video_id"]: r for r in gem_results}

    csv_rows: list[dict[str, Any]] = []
    for row in videos:
        vid = row["video_id"]
        mr = md_by_id[vid]
        gr = gem_by_id[vid]
        csv_rows.append(
            {
                "video_id": vid,
                "video_url": row.get("canonical_url", ""),
                "channel_name": row.get("channel_name", ""),
                "title": row.get("title", ""),
                "duration_hms": row.get("duration_hms", ""),
                "declared_audio_language": row.get("declared_audio_language", ""),
                "markitdown_status": mr.get("status", ""),
                "markitdown_segments": mr.get("segment_count", 0),
                "markitdown_timestamps_preserved": mr.get("timestamps_preserved", False),
                "markitdown_processing_seconds": mr.get("processing_seconds", 0.0),
                "gemini_model": gr.get("model", ""),
                "gemini_api_surface": gr.get("api_surface", "interactions.create"),
                "gemini_status": gr.get("status", ""),
                "gemini_error": gr.get("error_message") or "",
                "gemini_primary_language": gr.get("primary_language") or "",
                "gemini_transcript_segments": gr.get("transcript_segments_count", 0),
                "gemini_destinations": gr.get("destinations_count", 0),
                "gemini_pois": gr.get("pois_count", 0),
                "gemini_frames": gr.get("frames_count", 0),
                "gemini_processing_seconds": gr.get("processing_seconds", 0.0),
                "gemini_total_tokens": gr.get("total_tokens") or "",
                "gemini_cost_label": gr.get("cost_label") or "",
            }
        )

    csv_path = reports_dir / "five_video_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    md_available = sum(1 for r in md_results if r["status"] == "success")
    gem_success = sum(1 for r in gem_results if r["status"] == "success")
    model_used = gem_results[0]["model"] if gem_results else DEFAULT_GEMINI_MODEL

    lines = [
        "# Five-Video YouTube Transcript POC — MarkItDown vs Gemini (`gemini-helium` Interactions API)",
        "",
        f"- **Generated at (UTC):** `{now_iso}`",
        f"- **`markitdown` version:** `{markitdown_version}`",
        f"- **`google-genai` SDK version:** `{genai_version}`",
        "- **Gemini API surface:** `client.interactions.create(...)`",
        f"- **Target Gemini model:** `{model_used}`",
        f"- **Approach A (MarkItDown local captions) succeeded:** `{md_available} / {len(videos)}`",
        f"- **Approach B (Gemini Interactions API) succeeded:** `{gem_success} / {len(videos)}`",
        f"- **Approach B failures / blockers:** `{len(gem_failures)}` (see [gemini_failures.json](gemini_failures.json))",
        "- **Embeddings / vector DB / RAG / 50-video batch started:** `False`",
        "",
        "## 1. Per-Video Execution Results",
        "",
        "| Video ID | Duration | Declared Audio | MarkItDown | Gemini (`gemini-helium`) | Time (s) | Tokens | Error / Blocker |",
        "|---|---:|---|---|---|---:|---:|---|",
    ]
    for r in csv_rows:
        err = (r["gemini_error"] or "none").replace("|", "\\|")
        tok = r["gemini_total_tokens"] if r["gemini_total_tokens"] != "" else "n/a"
        lines.append(
            f"| `{r['video_id']}` | {r['duration_hms']} | `{r['declared_audio_language']}` | "
            f"`{r['markitdown_status']}` | `{r['gemini_status']}` | {r['gemini_processing_seconds']} | {tok} | {err} |"
        )

    lines.extend(
        [
            "",
            "## 2. Pricing & Usage Note",
            "",
            f"> {PRICING_NOTE}",
            "",
            "## 3. Side-by-Side Comparison Matrix",
            "",
            "| Metric | MarkItDown (Local Captions) | Gemini (`gemini-helium`, Interactions API) |",
            "|---|---|---|",
            f"| Transcript availability | {md_available}/5 (`not_available` — no local caption files) | {gem_success}/5 |",
            '| API surface | Local SRT/VTT/TXT only (`youtube-transcript-api` blocked) | `client.interactions.create` with `{"type": "video", "uri": video_url}` |',
            "| Hindi / Devanagari handling | Verified offline on synthetic fixtures only | Pending live API run |",
            "| Hinglish handling | Preserves mixed text verbatim | Pending live API run |",
            "| Timestamp preservation | Preserved via `parse_caption_file_segments()` | Prompted; unverified until live API run |",
            "| Visual scene understanding | Not supported by transcript alone | Supported via direct YouTube video input |",
            "| Processing time | `0.0s` (no local files) | Recorded per request above |",
            "| Cost | `$0.00` | See pricing note above; no invented cost figures |",
            "",
            "## 4. Next Step to Execute Live API Calls",
            "",
            "1. Create `youtube-rag-poc/.env` (from `.env.example`) and set `GEMINI_API_KEY=<your-key>`.",
            "2. Run the single-video smoke call first: `.\\.venv\\Scripts\\python.exe -m src.five_video_experiment --video-id 0WOAd9cdAUA`",
            "3. After verifying `0WOAd9cdAUA`, run all five: `.\\.venv\\Scripts\\python.exe -m src.five_video_experiment`",
            "",
        ]
    )
    (reports_dir / "five_video_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Five-video MarkItDown vs Gemini Interactions API POC")
    parser.add_argument(
        "--video-id",
        type=str,
        default=None,
        help="Optional single video ID from the selected five-video set (e.g. 0WOAd9cdAUA)",
    )
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent.parent
    videos = load_selected_videos(base_dir / "metadata" / "videos.csv", only_video_id=args.video_id)
    md_results = run_approach_a_markitdown_local(videos, base_dir)
    gem_results, gem_failures = run_approach_b_gemini(videos, base_dir)
    write_comparison_outputs(videos, md_results, gem_results, gem_failures, base_dir)

    md_ok = sum(1 for r in md_results if r["status"] == "success")
    gem_ok = sum(1 for r in gem_results if r["status"] == "success")
    print(
        f"Experiment run complete ({len(videos)} video(s)): MarkItDown={md_ok}/{len(videos)} succeeded, "
        f"Gemini={gem_ok}/{len(videos)} succeeded ({len(gem_failures)} failures/blockers)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
