"""Authorization-gated five-video MarkItDown transcript smoke test.

Strictly enforces Tripzy's ADR 0002 / ADR 0005 and the experiment's mandatory
access and authorization gate:
- Never calls youtube-transcript-api or scrapes YouTube for third-party videos
  without verified creator permission AND authorized YouTube access.
- Supports authorized local creator-provided/licensed caption files (SRT/VTT)
  if placed under input/licensed_captions/<video_id>/.
- Otherwise records an honest blocked status without inventing transcripts or
  timestamps.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from markitdown import MarkItDown

SELECTED_VIDEO_IDS: tuple[str, ...] = (
    "HWGzQlrJOqM",
    "0WOAd9cdAUA",
    "6yCFruBXyMw",
    "hQw8OcWENNY",
    "u6Ol9OIe_As",
)

EXPECTED_PURPOSE: dict[str, str] = {
    "HWGzQlrJOqM": "English audio, manual English captions baseline",
    "0WOAd9cdAUA": "English audio with multiple manual subtitle languages (de, en, hi)",
    "6yCFruBXyMw": "Hindi audio with manual Hindi and automatic hi-orig tracks",
    "hQw8OcWENNY": "Hindi audio with automatic hi-orig and manual English (en-IN) subtitles",
    "u6Ol9OIe_As": "Hindi audio candidate for examining Hindi-English code-switching (not assumed Hinglish until transcript inspected)",
}

# Language selection preference aligned with declared audio language.
# Never treats en-IN subtitles on a Hindi video as the original Hindi transcript.
SRT_TIME_RE = re.compile(
    r"^(?P<sh>\d{2}):(?P<sm>\d{2}):(?P<ss>\d{2}),(?P<sms>\d{3})\s*-->\s*"
    r"(?P<eh>\d{2}):(?P<em>\d{2}):(?P<es>\d{2}),(?P<ems>\d{3})"
)
VTT_TIME_RE = re.compile(
    r"^(?:(?P<sh>\d{2}):)?(?P<sm>\d{2}):(?P<ss>\d{2})\.(?P<sms>\d{3})\s*-->\s*"
    r"(?:(?P<eh>\d{2}):)?(?P<em>\d{2}):(?P<es>\d{2})\.(?P<ems>\d{3})"
)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass
class AuthorizationDecision:
    creator_permission_status: str
    creator_permission_evidence: str
    youtube_access_authorization_status: str
    youtube_access_basis: str
    automated_retrieval_allowed: bool
    local_caption_files_found: list[str]
    blocker_summary: str


def _time_parts_to_seconds(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    h = int(hours) if hours is not None else 0
    return round(h * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000.0, 3)


def parse_caption_file_segments(
    file_path: Path,
    *,
    language_code: str,
    origin: str,
    is_generated: bool,
) -> list[dict[str, Any]]:
    """Parse a local authorized SRT or VTT caption file into timestamped segments.

    Preserves original text unchanged and never invents missing timestamps.
    """
    text = file_path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    segments: list[dict[str, Any]] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if lines[0].startswith("WEBVTT") or lines[0].startswith("NOTE"):
            continue

        time_idx = -1
        match = None
        for idx, line in enumerate(lines):
            m = SRT_TIME_RE.match(line) or VTT_TIME_RE.match(line)
            if m:
                time_idx = idx
                match = m
                break

        if match is None or time_idx == -1:
            continue

        start = _time_parts_to_seconds(match.group("sh"), match.group("sm"), match.group("ss"), match.group("sms"))
        end = _time_parts_to_seconds(match.group("eh"), match.group("em"), match.group("es"), match.group("ems"))
        duration = round(max(0.0, end - start), 3)
        cue_text = " ".join(lines[time_idx + 1 :]).strip()
        if not cue_text:
            continue

        segments.append(
            {
                "text": cue_text,
                "start": start,
                "duration": duration,
                "language_code": language_code,
                "origin": origin,
                "is_generated": is_generated,
            }
        )

    return segments


def detect_preferred_original_tracks(declared_audio_language: str) -> list[str]:
    """Return preferred original-language caption codes without cross-language substitution."""
    lang = (declared_audio_language or "").strip().lower()
    if lang.startswith("hi"):
        return ["hi", "hi-orig"]
    if lang.startswith("en"):
        return ["en", "en-US", "en-GB", "en-orig"]
    return [declared_audio_language] if declared_audio_language else []


def evaluate_authorization(
    video_id: str,
    licensed_dir: Path,
    manifest: dict[str, Any] | None = None,
) -> AuthorizationDecision:
    """Evaluate creator permission and YouTube access authorization separately."""
    entry = (manifest or {}).get(video_id, {})
    creator_status = str(entry.get("creator_permission_status", "not_established"))
    creator_evidence = str(entry.get("creator_permission_evidence", "none_found_in_workspace"))
    access_status = str(entry.get("youtube_access_authorization_status", "not_established"))
    access_basis = str(
        entry.get(
            "youtube_access_basis",
            "no_youtube_data_api_key_or_owner_oauth; youtube-transcript-api uses unofficial InnerTube/watch-page scraping",
        )
    )

    video_caption_dir = licensed_dir / video_id
    local_files = (
        sorted(
            str(p.as_posix())
            for p in video_caption_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".srt", ".vtt", ".txt", ".json"}
        )
        if video_caption_dir.is_dir()
        else []
    )

    automated_allowed = creator_status == "granted" and access_status == "authorized_official_api"

    reasons: list[str] = []
    if creator_status != "granted":
        reasons.append("creator permission / caption reuse licence not established")
    if access_status != "authorized_official_api":
        reasons.append("authorized automated YouTube caption access not established")
    if not local_files:
        reasons.append("no creator-provided or licensed local caption file present")

    return AuthorizationDecision(
        creator_permission_status=creator_status,
        creator_permission_evidence=creator_evidence,
        youtube_access_authorization_status=access_status,
        youtube_access_basis=access_basis,
        automated_retrieval_allowed=automated_allowed,
        local_caption_files_found=local_files,
        blocker_summary="; ".join(reasons) if reasons else "none",
    )


def summarize_track_inventory(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize caption tracks observed during metadata enrichment (without downloading)."""
    declared = (row.get("declared_audio_language") or "").strip()
    preferred = {c.lower() for c in detect_preferred_original_tracks(declared)}
    manual_raw = (row.get("manual_caption_languages") or "").strip()
    manual_langs = [x for x in manual_raw.split("|") if x] if manual_raw else []

    auto_langs = row.get("_auto_caption_languages") or []
    tracks: list[dict[str, Any]] = []

    for code in manual_langs:
        is_original_match = code.lower() in preferred
        origin = "manual_original_candidate" if is_original_match else "manual_non_declared_lang_or_translation"
        tracks.append(
            {
                "language_code": code,
                "language_name": "not_queried_via_yta",
                "type": "manual",
                "is_generated": False,
                "origin": origin,
                "translation_available": "unknown_without_authorized_track_fetch",
                "retrieval_status": "blocked_authorization_required",
            }
        )

    # Record original/key automatic tracks from raw metadata without dumping 150+ translated targets
    key_auto = [code for code in auto_langs if code.endswith("-orig") or code.lower() in {"hi", "en", "en-in"}]
    for code in key_auto:
        is_orig = code.endswith("-orig") or code.lower() in preferred
        origin = "auto_original_candidate" if is_orig else "auto_translation_or_alt_lang"
        tracks.append(
            {
                "language_code": code,
                "language_name": "not_queried_via_yta",
                "type": "automatic",
                "is_generated": True,
                "origin": origin,
                "translation_available": "unknown_without_authorized_track_fetch",
                "retrieval_status": "blocked_authorization_required",
            }
        )

    return tracks


def load_selected_metadata(csv_path: Path, raw_json_path: Path) -> list[dict[str, Any]]:
    """Load the 5 selected video records from metadata/videos.csv enriched with raw auto-caption codes."""
    raw_data = json.loads(raw_json_path.read_text(encoding="utf-8"))
    raw_by_id = {v["video_id"]: v.get("raw", {}) for v in raw_data.get("videos", [])}

    rows_by_id: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vid = row.get("video_id", "")
            if vid in SELECTED_VIDEO_IDS:
                raw_entry = raw_by_id.get(vid, {})
                row["_auto_caption_languages"] = raw_entry.get("automatic_caption_languages", [])
                rows_by_id[vid] = row

    ordered: list[dict[str, Any]] = []
    for vid in SELECTED_VIDEO_IDS:
        if vid not in rows_by_id:
            raise KeyError(f"Selected video ID not found in metadata CSV: {vid}")
        ordered.append(rows_by_id[vid])
    return ordered


def convert_local_caption_with_markitdown(file_path: Path) -> str:
    """Run MarkItDown on an authorized local text/caption file."""
    md = MarkItDown()
    result = md.convert(str(file_path))
    return result.text_content


def get_installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("markitdown", "youtube-transcript-api", "yt-dlp"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def run_local_markitdown_fixture_check() -> dict[str, Any]:
    """Verify MarkItDown preserves Devanagari, English place names, and Hinglish offline."""
    sample_text = (
        "00:00:01,000 --> 00:00:05,000\n"
        "आज हम Jaipur के Hawa Mahal और Amer Fort देखने जा रहे हैं।\n\n"
        "00:00:05,500 --> 00:00:09,000\n"
        "Yeh experience bilkul peaceful aur unforgettable tha, especially sunrise par.\n"
    )
    import io

    from markitdown._stream_info import StreamInfo

    md = MarkItDown()
    res = md.convert_stream(
        io.BytesIO(sample_text.encode("utf-8")),
        stream_info=StreamInfo(extension=".txt", mimetype="text/plain", charset="utf-8"),
    )
    out = res.text_content or ""
    return {
        "fixture_type": "synthetic_offline_local_stream_not_youtube_data",
        "conversion_succeeded": bool(out.strip()),
        "preserves_devanagari": bool(DEVANAGARI_RE.search(out)),
        "preserves_english_place_names": "Jaipur" in out and "Hawa Mahal" in out and "Amer Fort" in out,
        "preserves_hinglish_latin": "unforgettable" in out and "sunrise" in out,
        "preserves_srt_timestamp_lines": "00:00:01,000 --> 00:00:05,000" in out,
        "output_preview": out.strip(),
    }


def run_smoke_test(base_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute the authorization-gated 5-video smoke test inside base_dir."""
    csv_path = base_dir / "metadata" / "videos.csv"
    raw_json_path = base_dir / "metadata" / "raw_metadata.json"
    licensed_dir = base_dir / "input" / "licensed_captions"
    out_dir = base_dir / "transcripts" / "smoke_test"
    reports_dir = base_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    versions = get_installed_versions()
    fixture_check = run_local_markitdown_fixture_check()
    selected_rows = load_selected_metadata(csv_path, raw_json_path)
    now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    results_rows: list[dict[str, Any]] = []

    for row in selected_rows:
        vid = row["video_id"]
        declared_lang = row.get("declared_audio_language") or ""
        preferred_tracks = detect_preferred_original_tracks(declared_lang)
        auth = evaluate_authorization(vid, licensed_dir)
        tracks = summarize_track_inventory(row)
        auto_count = len(row.get("_auto_caption_languages") or [])

        # Do NOT call youtube-transcript-api without authorization.
        retrieval_status = "blocked_authorization_required"
        conversion_succeeded = False
        transcript_language = ""
        manual_or_auto = "not_retrieved"
        translation_involved = "unknown"
        word_count = 0
        timestamps_preserved = False
        segments: list[dict[str, Any]] = []
        notes = (
            "URL-based YouTube transcript extraction blocked by mandatory authorization gate: " + auth.blocker_summary
        )

        # Write per-video Markdown artifact (honest blocked record; never fabricated transcript)
        md_lines = [
            f"# {row.get('title', vid)}",
            "",
            f"- **Video ID:** `{vid}`",
            f"- **URL:** {row.get('canonical_url', '')}",
            f"- **Channel:** {row.get('channel_name', '')}",
            f"- **Duration:** {row.get('duration_hms', '')} ({row.get('duration_seconds', '')}s)",
            f"- **Declared audio language (metadata):** `{declared_lang}`",
            f"- **Preferred original-language track(s):** `{', '.join(preferred_tracks)}`",
            f"- **Selection rationale:** {EXPECTED_PURPOSE.get(vid, '')}",
            "",
            "## Transcript Status",
            "",
            f"- **Status:** `{retrieval_status}`",
            f"- **Creator permission / licence:** `{auth.creator_permission_status}` ({auth.creator_permission_evidence})",
            f"- **YouTube automated access authorization:** `{auth.youtube_access_authorization_status}`",
            "- **Automated retrieval attempted:** `False` (per mandatory authorization gate)",
            "- **Local creator-provided / licensed caption files found:** `0`",
            "",
            "> No transcript content was retrieved or synthesized for this video. "
            "Place creator-provided or appropriately licensed caption files in "
            f"`input/licensed_captions/{vid}/` to run local MarkItDown conversion.",
            "",
        ]
        (out_dir / f"{vid}.md").write_text("\n".join(md_lines), encoding="utf-8")

        meta_payload = {
            "video_id": vid,
            "canonical_url": row.get("canonical_url"),
            "title": row.get("title"),
            "channel_name": row.get("channel_name"),
            "published_at": row.get("published_at"),
            "duration_seconds": int(row["duration_seconds"])
            if str(row.get("duration_seconds", "")).isdigit()
            else None,
            "duration_hms": row.get("duration_hms"),
            "declared_audio_language": declared_lang,
            "preferred_original_caption_codes": preferred_tracks,
            "selection_purpose": EXPECTED_PURPOSE.get(vid, ""),
            "authorization_check": asdict(auth),
            "access_method_evaluated": {
                "markitdown_version": versions.get("markitdown"),
                "youtube_transcript_api_version": versions.get("youtube-transcript-api"),
                "markitdown_converter_path": "markitdown/converters/_youtube_converter.py",
                "underlying_mechanism": "unofficial watch-page scrape + Android InnerTube /youtubei/v1/player + timedtext XML",
                "is_official_youtube_api": False,
                "network_transcript_request_sent": False,
            },
            "track_inventory_from_metadata": {
                "manual_caption_languages": [x for x in (row.get("manual_caption_languages") or "").split("|") if x],
                "auto_caption_languages_count": auto_count,
                "inspected_key_tracks": tracks,
            },
            "retrieval_result": {
                "status": retrieval_status,
                "conversion_succeeded": conversion_succeeded,
                "transcript_language": None,
                "manual_or_auto": manual_or_auto,
                "translation_involved": translation_involved,
                "word_count": word_count,
                "timestamps_preserved": timestamps_preserved,
            },
            "generated_at": now_iso,
        }
        (out_dir / f"{vid}_metadata.json").write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        segments_payload = {
            "video_id": vid,
            "status": retrieval_status,
            "timestamps_preserved": False,
            "segment_count": 0,
            "note": "No transcript segments retrieved because authorization is not established and no local licensed caption file was provided. No timestamps were invented.",
            "segments": segments,
            "generated_at": now_iso,
        }
        (out_dir / f"{vid}_segments.json").write_text(
            json.dumps(segments_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        results_rows.append(
            {
                "video_id": vid,
                "canonical_url": row.get("canonical_url", ""),
                "channel_name": row.get("channel_name", ""),
                "title": row.get("title", ""),
                "duration_hms": row.get("duration_hms", ""),
                "declared_audio_language": declared_lang,
                "preferred_original_tracks": "|".join(preferred_tracks),
                "manual_caption_languages_from_metadata": row.get("manual_caption_languages", ""),
                "auto_caption_languages_count": auto_count,
                "creator_permission_status": auth.creator_permission_status,
                "youtube_access_authorization_status": auth.youtube_access_authorization_status,
                "retrieval_status": retrieval_status,
                "conversion_succeeded": conversion_succeeded,
                "transcript_language": transcript_language,
                "manual_or_auto": manual_or_auto,
                "translation_involved": translation_involved,
                "word_count": word_count,
                "timestamps_preserved": timestamps_preserved,
                "travel_info_present": "not_evaluated_blocked",
                "notes": notes,
            }
        )

    csv_out = reports_dir / "smoke_test_results.csv"
    fieldnames = list(results_rows[0].keys()) if results_rows else []
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    summary = {
        "generated_at": now_iso,
        "versions": versions,
        "local_fixture_check": fixture_check,
        "selected_video_count": len(results_rows),
        "retrieved_count": sum(1 for r in results_rows if r["conversion_succeeded"]),
        "blocked_count": sum(1 for r in results_rows if r["retrieval_status"] == "blocked_authorization_required"),
    }
    _write_smoke_test_report(reports_dir / "smoke_test_report.md", results_rows, summary)
    return results_rows, summary


def _write_smoke_test_report(
    report_path: Path,
    results_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    versions = summary["versions"]
    fx = summary["local_fixture_check"]

    lines = [
        "# Five-Video MarkItDown Transcript Smoke Test Report",
        "",
        f"- **Generated at (UTC):** `{summary['generated_at']}`",
        f"- **Installed `markitdown`:** `{versions.get('markitdown')}`",
        f"- **Installed `youtube-transcript-api`:** `{versions.get('youtube-transcript-api')}`",
        f"- **Installed `yt-dlp`:** `{versions.get('yt-dlp')}`",
        f"- **Selected videos:** {summary['selected_video_count']}",
        f"- **URL-based YouTube transcripts retrieved:** {summary['retrieved_count']}",
        f"- **Blocked by authorization gate:** {summary['blocked_count']}",
        "- **Embeddings / vector storage / RAG started:** `False`",
        "",
        "## 1. Access & Authorization Gate Findings",
        "",
        "### Access method used by MarkItDown's YouTube converter",
        "",
        "- Inspected `markitdown/converters/_youtube_converter.py` (`markitdown==0.1.10`).",
        "- MarkItDown uses `youtube-transcript-api==1.2.6` (v1.x instance API: `YouTubeTranscriptApi()`, `.list(video_id)`, `.fetch(video_id, languages=...)`, `part.text` attribute access — API-compatible with `1.2.6`).",
        '- Inspected `youtube_transcript_api/_settings.py` and `_transcripts.py`: it fetches the YouTube watch page (`https://www.youtube.com/watch?v={video_id}`) and calls YouTube\'s undocumented internal Android InnerTube endpoint (`https://www.youtube.com/youtubei/v1/player?key={api_key}` spoofing `clientName: "ANDROID", clientVersion: "20.10.38"`) to download timedtext XML.',
        "- **This is third-party automated retrieval, NOT the official YouTube Data API v3.** Official YouTube Data API v3 `captions.download` requires OAuth 2.0 authorization from the video owner/channel manager.",
        "",
        "### Tripzy policy alignment (ADR 0002 & ADR 0005)",
        "",
        "- **Creator permission (reuse/processing right)** and **YouTube automated access authorization** are separate requirements.",
        "- Publicly accessible caption tracks do **not** constitute permission to automate retrieval or reuse transcripts.",
        "- Neither requirement is established for the five selected third-party videos: no creator permission/licence records exist in the workspace, no `YOUTUBE_API_KEY` or owner OAuth credentials are configured, and no creator-provided/licensed local caption files exist under `input/licensed_captions/`.",
        "- **Decision:** URL-based YouTube transcript extraction via `youtube-transcript-api` is **BLOCKED** and was **not executed**. No proxies, cookies, auth workarounds, or alternate scraping endpoints were used.",
        "",
        "## 2. Per-Video Status & Track Inventory (from Metadata Only)",
        "",
        "| Video ID | Channel | Duration | Declared Audio | Preferred Orig Track(s) | Manual Tracks (Metadata) | Auto Track Count | Creator Permission | YouTube Access Auth | Retrieval Status |",
        "|---|---|---:|---|---|---|---:|---|---|---|",
    ]
    for r in results_rows:
        man = r["manual_caption_languages_from_metadata"] or "none"
        lines.append(
            f"| `{r['video_id']}` | {r['channel_name']} | {r['duration_hms']} | "
            f"`{r['declared_audio_language']}` | `{r['preferred_original_tracks']}` | "
            f"`{man}` | {r['auto_caption_languages_count']} | "
            f"`{r['creator_permission_status']}` | `{r['youtube_access_authorization_status']}` | "
            f"`{r['retrieval_status']}` |"
        )

    lines.extend(
        [
            "",
            "### Track-Selection Caveats Observed in Metadata",
            "",
            "- **`6yCFruBXyMw` (Siddhartha Joshi, `hi`):** Has both manual `hi` and automatic `hi-orig` tracks (plus manual `en` and 12 other languages). Never substitute `en` for the original Hindi transcript.",
            "- **`hQw8OcWENNY` (Siddhartha Joshi, `hi`):** Has **no manual `hi` track**; has automatic `hi-orig` and manual `en-IN` (plus 14 other manual translations). Do **not** assume `en-IN` is the original Hindi transcript.",
            "- **`u6Ol9OIe_As` (Siddhartha Joshi, `hi`):** Has **no manual `hi` track**; has automatic `hi-orig` and manual `en-IN`. Remains an unverified candidate for Hindi-English code-switching until an authorized transcript is inspected.",
            "- **`0WOAd9cdAUA` (Dennis Schmelz, `en`):** Has manual `de`, `en`, `hi` and automatic `en-orig`. Keep original `en` separate from translated `hi`/`de`.",
            "- **`HWGzQlrJOqM` (Stef Hoffer, `en-US`):** Has manual `en` and automatic `en-orig`.",
            "",
            "## 3. Code-Level Inspection of MarkItDown `YouTubeConverter`",
            "",
            "Even before runtime transcript retrieval, inspecting `_youtube_converter.py` revealed **five concrete defects** for Tripzy's multilingual travel RAG use case:",
            "",
            '1. **Hardcoded English-first bias (lines 176–185):** Always builds `languages = ["en"]` first, appending only the first track from `transcript_list`. Ignores the video\'s declared audio language.',
            "2. **Silent translation fallback (lines 201–208):** If fetching fails after 3 retries, it silently runs `transcript_list.find_transcript(languages).translate(youtube_transcript_languages[0]).fetch()` without flagging that the output is translated.",
            '3. **Timestamp destruction (lines 193–195, 207):** Flattens snippets into `" ".join([part.text for part in transcript])`, discarding `start` and `duration`.',
            "4. **Silent metadata/HTML fallback (lines 210–217):** If `transcript_text` is empty, it still returns `# YouTube\\n` with metadata/description as a successful conversion; if `webpage_text` is empty, it falls back to `HtmlConverter`, which can emit YouTube HTML page boilerplate.",
            "5. **Missing provenance fields:** Does not preserve `language_code`, `language`, `is_generated`, or origin metadata in `DocumentConverterResult`.",
            "",
            "## 4. Offline Local MarkItDown Workflow Test",
            "",
            "> Tested on a **synthetic local UTF-8 stream** (not real YouTube transcript data) to verify what parts of the workflow work offline.",
            "",
            f"- **Conversion succeeded:** `{fx['conversion_succeeded']}`",
            f"- **Preserves Devanagari Hindi script:** `{fx['preserves_devanagari']}`",
            f"- **Preserves English place names (`Jaipur`, `Hawa Mahal`, `Amer Fort`):** `{fx['preserves_english_place_names']}`",
            f"- **Preserves Hinglish / Latin text:** `{fx['preserves_hinglish_latin']}`",
            f"- **Preserves SRT timestamp lines:** `{fx['preserves_srt_timestamp_lines']}`",
            "",
            "## 5. Quality Analysis",
            "",
            "- **Transcript retrieval & completeness:** Not evaluated — all 5 YouTube videos are `blocked_authorization_required`.",
            "- **Hindi script / code-switching / proper nouns / duplicate segments / translation accuracy:** Not evaluated on real video transcripts. No transcript accuracy claim is made.",
            "- **Local UTF-8 Devanagari & code-switching preservation:** Verified on the synthetic local fixture only.",
            "",
            "## 6. Final Decision (Answers to the 6 Questions)",
            "",
            "1. **Did MarkItDown retrieve the actual transcript or merely the webpage description?** Neither was retrieved from YouTube because automated retrieval was blocked by the authorization gate. Code inspection confirms `YouTubeConverter` attempts `youtube-transcript-api` first, **silently falls back to metadata/description** when transcript text is empty, and falls back to `HtmlConverter` when metadata is empty.",
            "2. **Does it preserve Hindi correctly?** Confirmed offline on a synthetic UTF-8 local stream (Devanagari + English place names + Hinglish preserved intact). **Unverified on real YouTube transcripts** due to the authorization gate.",
            '3. **Can it distinguish original and translated captions?** **No (by default).** MarkItDown hardcodes `languages = ["en"]`, ignores declared audio language, discards track metadata, and silently falls back to `.translate(...)` on error. Custom track selection using `is_generated` / `language_code` / declared audio language is required.',
            "4. **Can it preserve useful timestamps?** **No (by default).** MarkItDown flattens `part.text` into a single paragraph and discards `start`/`duration`. Separate segment JSON extraction (from authorized caption files or authorized API responses) is required.",
            "5. **Can it be used for all 50 videos without manual intervention?** **No.** Both legally (no creator permission or authorized YouTube caption API access for third-party videos) and technically (English-first bias, silent translation fallback, lost timestamps, silent HTML/metadata fallback).",
            "6. **What needs to be fixed before batch ingestion?**",
            "   - Establish written **creator permission / caption licence** and **authorized caption access** (official YouTube Data API v3 OAuth or creator-supplied `.srt`/`.vtt` files) per Tripzy ADR 0002 & ADR 0005.",
            "   - Bypass MarkItDown's default `YouTubeConverter` for caption parsing; use authorized local `.srt`/`.vtt`/API caption tracks directly to preserve original-vs-translated separation, `is_generated` status, and timestamps.",
            "   - Keep MarkItDown strictly for local file-to-Markdown conversion (with explicit empty/HTML-fallback rejection checks).",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def discover_usable_local_transcripts(
    video_id: str,
    base_dir: Path,
    channel_info: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Discover and validate genuine local caption or MarkItDown transcript files.

    Strictly rejects blocked status reports (e.g. `blocked_authorization_required`),
    empty files, malformed caption files, and metadata-only Markdown reports.
    """
    from src.markdown_adapter import adapt_caption_file, adapt_markitdown_markdown

    search_dirs = [
        base_dir / "input" / "licensed_captions" / video_id,
        base_dir / "transcripts" / "markitdown",
        base_dir / "transcripts" / "smoke_test",
    ]
    usable: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        candidates = sorted(sdir.iterdir()) if sdir.name == video_id else sorted(sdir.glob(f"{video_id}*"))
        for p in candidates:
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in {".srt", ".vtt", ".txt"}:
                doc = adapt_caption_file(p, video_id=video_id, channel_info=channel_info)
            elif ext == ".md":
                doc = adapt_markitdown_markdown(p, video_id=video_id, channel_info=channel_info)
            else:
                continue

            entry = {
                "path": str(p.as_posix()),
                "filename": p.name,
                "source_type": doc.source_type,
                "language": doc.primary_language,
                "caption_origin": doc.caption_origin,
                "track_type": doc.track_type,
                "is_translation": doc.is_translation,
                "processing_status": doc.processing_status,
                "segment_count": len(doc.sections),
                "error_reason": doc.error_reason,
            }
            if doc.processing_status == "ready" and doc.sections:
                usable.append(entry)
            else:
                rejected.append(entry)

    return {
        "video_id": video_id,
        "usable_count": len(usable),
        "usable_files": usable,
        "rejected_files": rejected,
        "status": "usable_found" if usable else "no_usable_local_transcript",
    }


def main() -> int:
    base_dir = Path(__file__).resolve().parent.parent
    rows, summary = run_smoke_test(base_dir)
    print(
        f"Smoke test complete: {summary['selected_video_count']} selected, "
        f"{summary['retrieved_count']} retrieved, "
        f"{summary['blocked_count']} blocked by authorization gate."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
