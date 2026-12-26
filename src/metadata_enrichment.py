"""Metadata enrichment module for the Tripzy YouTube Travel RAG POC.

Reads YouTube URLs from input/videos.txt, validates URL formats, extracts
video IDs, detects duplicates, and retrieves metadata using YouTube Data API v3
when an API key is configured, or yt-dlp in strict metadata-only mode
otherwise. Never downloads videos and never bypasses access restrictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

API_KEY_ENV_VARS = ("YOUTUBE_API_KEY", "YOUTUBE_DATA_API_KEY")
ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Conservative travel destination gazetteer for provisional metadata tagging only.
# Kept explicitly provisional until MarkItDown transcript verification.
PROVISIONAL_DESTINATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Goa", re.compile(r"\b(?:north\s+goa|south\s+goa|goa)\b", re.I)),
    ("Jaipur", re.compile(r"\bjaipur\b", re.I)),
    ("Udaipur", re.compile(r"\budaipur\b", re.I)),
    ("Jodhpur", re.compile(r"\bjodhpur\b", re.I)),
    ("Jaisalmer", re.compile(r"\bjaisalmer\b", re.I)),
    ("Rajasthan", re.compile(r"\brajasthan\b", re.I)),
    ("Manali", re.compile(r"\bmanali\b", re.I)),
    ("Shimla", re.compile(r"\bshimla\b", re.I)),
    ("Kasol", re.compile(r"\bkasol\b", re.I)),
    ("Spiti Valley", re.compile(r"\bspiti\b", re.I)),
    ("Himachal Pradesh", re.compile(r"\bhimachal\b", re.I)),
    ("Leh / Ladakh", re.compile(r"\b(?:ladakh|leh)\b", re.I)),
    ("Kashmir", re.compile(r"\b(?:kashmir|srinagar|gulmarg|pahalgam|sonamarg)\b", re.I)),
    ("Rishikesh", re.compile(r"\brishikesh\b", re.I)),
    ("Mussoorie", re.compile(r"\bmussoorie\b", re.I)),
    ("Nainital", re.compile(r"\bnainital\b", re.I)),
    ("Uttarakhand", re.compile(r"\buttarakhand\b", re.I)),
    ("Varanasi", re.compile(r"\b(?:varanasi|banaras|kashi)\b", re.I)),
    ("Agra", re.compile(r"\b(?:agra|taj\s+mahal)\b", re.I)),
    ("Delhi", re.compile(r"\b(?:new\s+delhi|delhi)\b", re.I)),
    ("Mumbai", re.compile(r"\bmumbai\b", re.I)),
    ("Pune", re.compile(r"\bpune\b", re.I)),
    ("Lonavala", re.compile(r"\blonavala\b", re.I)),
    ("Mahabaleshwar", re.compile(r"\bmahabaleshwar\b", re.I)),
    ("Bengaluru", re.compile(r"\b(?:bengaluru|bangalore)\b", re.I)),
    ("Coorg", re.compile(r"\b(?:coorg|kodagu)\b", re.I)),
    ("Mysore", re.compile(r"\b(?:mysore|mysuru)\b", re.I)),
    ("Hampi", re.compile(r"\bhampi\b", re.I)),
    ("Gokarna", re.compile(r"\bgokarna\b", re.I)),
    ("Kerala", re.compile(r"\b(?:kerala|munnar|alleppey|alappuzha|kochi|varkala|wayanad)\b", re.I)),
    ("Ooty", re.compile(r"\b(?:ooty|udhagamandalam)\b", re.I)),
    ("Kodaikanal", re.compile(r"\bkodaikanal\b", re.I)),
    ("Pondicherry", re.compile(r"\b(?:pondicherry|puducherry)\b", re.I)),
    ("Chennai", re.compile(r"\bchennai\b", re.I)),
    ("Hyderabad", re.compile(r"\bhyderabad\b", re.I)),
    ("Kolkata", re.compile(r"\bkolkata\b", re.I)),
    ("Darjeeling", re.compile(r"\bdarjeeling\b", re.I)),
    ("Sikkim", re.compile(r"\b(?:sikkim|gangtok)\b", re.I)),
    ("Meghalaya", re.compile(r"\b(?:meghalaya|shillong|cherrapunji|sohra|dawki)\b", re.I)),
    ("Arunachal Pradesh", re.compile(r"\b(?:arunachal|tawang|ziro)\b", re.I)),
    ("Assam", re.compile(r"\b(?:assam|guwahati|kaziranga|majuli)\b", re.I)),
    ("Andaman", re.compile(r"\b(?:andaman|havelock|port\s+blair)\b", re.I)),
    ("Lakshadweep", re.compile(r"\blakshadweep\b", re.I)),
    ("Vietnam", re.compile(r"\b(?:vietnam|hanoi|ho\s+chi\s+minh|da\s+nang|phu\s+quoc|ha\s+long)\b", re.I)),
    ("Thailand", re.compile(r"\b(?:thailand|bangkok|phuket|krabi|chiang\s+mai|koh\s+samui)\b", re.I)),
    ("Bali / Indonesia", re.compile(r"\b(?:bali|indonesia|ubud|nusa\s+penida)\b", re.I)),
    ("Singapore", re.compile(r"\bsingapore\b", re.I)),
    ("Malaysia", re.compile(r"\b(?:malaysia|kuala\s+lumpur|langkawi)\b", re.I)),
    ("Dubai / UAE", re.compile(r"\b(?:dubai|abu\s+dhabi|uae)\b", re.I)),
    ("Sri Lanka", re.compile(r"\b(?:sri\s+lanka|colombo|ella|kandy|galle)\b", re.I)),
    ("Nepal", re.compile(r"\b(?:nepal|kathmandu|pokhara)\b", re.I)),
    ("Bhutan", re.compile(r"\b(?:bhutan|paro|thimphu)\b", re.I)),
    ("Japan", re.compile(r"\b(?:japan|tokyo|kyoto|osaka)\b", re.I)),
    (
        "Europe",
        re.compile(
            r"\b(?:europe|switzerland|paris|italy|rome|london|amsterdam|austria|spain|greece|santorini)\b", re.I
        ),
    ),
)

HINGLISH_HINTS_RE = re.compile(
    r"\b(?:kaise|kahan|kitna|kitne|kharcha|safar|ghoomne|ghume|yatra|mein|batao|dekho|chalo|hum|aap|pura|budget\s+mein)\b",
    re.I,
)


@dataclass
class UrlValidationResult:
    row_number: int
    input_url: str
    url_valid: bool
    url_format: str
    video_id: str | None
    canonical_url: str | None
    validation_error: str | None = None
    is_duplicate: bool = False
    duplicate_of_row: int | None = None


@dataclass
class EnrichedVideoRecord:
    row_number: int
    input_url: str
    url_valid: bool
    url_format: str
    video_id: str | None
    canonical_url: str | None
    is_duplicate: bool
    duplicate_of_row: int | None
    retrieval_method: str
    fetch_status: str
    fetch_error: str | None = None
    title: str | None = None
    channel_name: str | None = None
    channel_id: str | None = None
    channel_url: str | None = None
    description: str | None = None
    published_at: str | None = None
    duration_seconds: int | None = None
    duration_hms: str | None = None
    declared_audio_language: str | None = None
    caption_available: str = "unknown"
    manual_caption_languages: list[str] = field(default_factory=list)
    auto_caption_languages: list[str] = field(default_factory=list)
    provisional_language: str = "uncertain"
    language_classification_status: str = "provisional"
    provisional_destination: str = "uncertain"
    destination_classification_status: str = "provisional"
    availability: str | None = None
    view_count: int | None = None
    fetched_at: str = ""
    warnings: list[str] = field(default_factory=list)


def validate_and_parse_youtube_url(raw_line: str, row_number: int) -> UrlValidationResult:
    """Validate a YouTube URL and extract its 11-character video ID."""
    url = raw_line.strip()
    if not url:
        return UrlValidationResult(
            row_number=row_number,
            input_url=raw_line.rstrip("\r\n"),
            url_valid=False,
            url_format="empty",
            video_id=None,
            canonical_url=None,
            validation_error="Empty line",
        )

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return UrlValidationResult(
            row_number=row_number,
            input_url=url,
            url_valid=False,
            url_format="invalid_scheme",
            video_id=None,
            canonical_url=None,
            validation_error=f"Unsupported URL scheme: {parsed.scheme or 'none'}",
        )

    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return UrlValidationResult(
            row_number=row_number,
            input_url=url,
            url_valid=False,
            url_format="non_youtube_host",
            video_id=None,
            canonical_url=None,
            validation_error=f"Unsupported host: {host or 'none'}",
        )

    path_parts = [part for part in parsed.path.split("/") if part]
    video_id: str | None = None
    url_format = "unknown"

    if host in {"youtu.be", "www.youtu.be"}:
        url_format = "youtu.be"
        if path_parts:
            video_id = path_parts[0]
    elif parsed.path == "/watch":
        url_format = "watch"
        query_v = parse_qs(parsed.query).get("v", [])
        if query_v:
            video_id = query_v[0]
    elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed", "v"}:
        url_format = path_parts[0]
        video_id = path_parts[1]
    else:
        return UrlValidationResult(
            row_number=row_number,
            input_url=url,
            url_valid=False,
            url_format="unrecognized_path",
            video_id=None,
            canonical_url=None,
            validation_error=f"Unrecognized YouTube URL path: {parsed.path}",
        )

    if not video_id or not VIDEO_ID_RE.fullmatch(video_id):
        return UrlValidationResult(
            row_number=row_number,
            input_url=url,
            url_valid=False,
            url_format=url_format,
            video_id=None,
            canonical_url=None,
            validation_error=f"Invalid YouTube video ID extracted: {video_id!r}",
        )

    return UrlValidationResult(
        row_number=row_number,
        input_url=url,
        url_valid=True,
        url_format=url_format,
        video_id=video_id,
        canonical_url=f"https://www.youtube.com/watch?v={video_id}",
    )


def load_and_validate_urls(input_path: Path) -> list[UrlValidationResult]:
    """Read URLs from input_path, validate each line, and detect duplicates."""
    lines = input_path.read_text(encoding="utf-8").splitlines()
    results: list[UrlValidationResult] = []
    seen_video_ids: dict[str, int] = {}

    for idx, line in enumerate(lines, start=1):
        parsed = validate_and_parse_youtube_url(line, row_number=idx)
        if parsed.url_valid and parsed.video_id:
            if parsed.video_id in seen_video_ids:
                parsed.is_duplicate = True
                parsed.duplicate_of_row = seen_video_ids[parsed.video_id]
            else:
                seen_video_ids[parsed.video_id] = idx
        results.append(parsed)

    return results


def format_duration_hms(seconds: int | None) -> str | None:
    """Format integer seconds into H:MM:SS or M:SS."""
    if seconds is None or seconds < 0:
        return None
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def parse_iso8601_duration(duration_str: str | None) -> int | None:
    """Parse an ISO-8601 duration such as PT12M34S into total seconds."""
    if not duration_str:
        return None
    match = ISO_DURATION_RE.fullmatch(duration_str.strip())
    if not match:
        return None
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def normalize_ytdlp_published_date(info: dict[str, Any]) -> str | None:
    """Normalize yt-dlp upload_date / timestamp into ISO-8601 UTC or YYYY-MM-DD."""
    ts = info.get("timestamp") or info.get("release_timestamp")
    if isinstance(ts, (int, float)) and ts > 0:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    upload_date = info.get("upload_date")
    if isinstance(upload_date, str) and len(upload_date) == 8 and upload_date.isdigit():
        return f"{upload_date[0:4]}-{upload_date[4:6]}-{upload_date[6:8]}"
    return None


def extract_ytdlp_declared_language(info: dict[str, Any]) -> str | None:
    """Extract declared audio language from yt-dlp info dict when explicitly present."""
    direct_lang = info.get("language")
    if isinstance(direct_lang, str) and direct_lang.strip():
        return direct_lang.strip()

    audio_langs: list[str] = []
    for fmt in info.get("formats") or []:
        if not isinstance(fmt, dict):
            continue
        vcodec = fmt.get("vcodec")
        acodec = fmt.get("acodec")
        lang = fmt.get("language")
        if isinstance(lang, str) and lang.strip():
            # Prefer audio-only or audio-bearing stream language declarations
            if acodec and acodec != "none":
                if vcodec == "none":
                    return lang.strip()
                audio_langs.append(lang.strip())

    if audio_langs:
        unique_langs = sorted(set(audio_langs))
        if len(unique_langs) == 1:
            return unique_langs[0]
        return ",".join(unique_langs)
    return None


def classify_provisional_language(
    declared_audio_language: str | None,
    manual_captions: list[str],
    auto_captions: list[str],
    title: str | None,
    description: str | None,
) -> tuple[str, str]:
    """Return (provisional_language, classification_status).

    All inferred labels remain explicitly provisional until transcript verification.
    """
    if declared_audio_language:
        return declared_audio_language, "declared_metadata_provisional"

    combined_text = f"{title or ''}\n{description or ''}"
    has_devanagari = bool(DEVANAGARI_RE.search(combined_text))
    has_hinglish = bool(HINGLISH_HINTS_RE.search(combined_text))

    if has_devanagari or has_hinglish:
        return "hi_or_hinglish (uncertain)", "provisional"

    # Auto-captions in yt-dlp often expose the source-language tag (e.g. hi or en),
    # or include '-orig' suffix on original track in some extractors.
    orig_auto = [lang for lang in auto_captions if lang.endswith("-orig")]
    if len(orig_auto) == 1:
        return f"{orig_auto[0].removesuffix('-orig')} (from_auto_caption_tag_uncertain)", "provisional"

    if manual_captions:
        return f"uncertain (manual_captions: {', '.join(manual_captions[:5])})", "provisional"

    if auto_captions:
        # yt-dlp returns translated auto_captions across many languages; only treat a
        # small explicit set as a weak hint, otherwise keep uncertain.
        if len(auto_captions) <= 3:
            return f"uncertain (auto_captions: {', '.join(auto_captions)})", "provisional"
        return "uncertain (multiple_auto_caption_tracks)", "provisional"

    return "uncertain", "provisional"


def classify_provisional_destination(
    title: str | None,
    description: str | None,
) -> tuple[str, str]:
    """Conservatively infer destination candidates from title/description.

    Returns (provisional_destination, destination_classification_status).
    """
    title_text = title or ""
    desc_text = description or ""

    title_matches = [name for name, pattern in PROVISIONAL_DESTINATION_PATTERNS if pattern.search(title_text)]
    if title_matches:
        return "; ".join(title_matches), "provisional"

    desc_matches = [name for name, pattern in PROVISIONAL_DESTINATION_PATTERNS if pattern.search(desc_text)]
    if desc_matches:
        return "; ".join(desc_matches[:3]), "provisional_from_description"

    return "uncertain", "provisional"


def classify_fetch_error(exc: Exception) -> tuple[str, str]:
    """Map yt-dlp or API errors to honest, non-bypassing status codes."""
    msg = str(exc)
    lower = msg.lower()
    if "private video" in lower:
        return "private", msg
    if "sign in to confirm your age" in lower or "age-restricted" in lower or "age restricted" in lower:
        return "age_restricted", msg
    if "members-only" in lower or "join this channel" in lower:
        return "members_only", msg
    if "video unavailable" in lower or "has been removed" in lower or "this video is no longer available" in lower:
        return "unavailable", msg
    if "429" in lower or "too many requests" in lower or "rate limit" in lower:
        return "rate_limited", msg
    if "sign in to confirm you're not a bot" in lower or "bot" in lower and "confirm" in lower:
        return "bot_check_blocked", msg
    return "error", msg


def get_configured_youtube_api_key() -> tuple[str | None, str | None]:
    """Return (api_key, env_var_name) if a YouTube Data API key is configured."""
    for env_name in API_KEY_ENV_VARS:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val, env_name
    return None, None


def fetch_metadata_via_youtube_api(
    video_id: str,
    api_key: str,
    http_get: Callable[[str], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch video metadata and caption list using official YouTube Data API v3."""

    def _default_get(url: str) -> dict[str, Any]:
        req = Request(url, headers={"Accept": "application/json"})
        with urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    getter = http_get or _default_get
    videos_url = "https://www.googleapis.com/youtube/v3/videos?" + urlencode(
        {
            "part": "snippet,contentDetails,status,statistics",
            "id": video_id,
            "key": api_key,
        }
    )
    video_resp = getter(videos_url)
    items = video_resp.get("items") or []
    if not items:
        return {
            "fetch_status": "unavailable",
            "fetch_error": "Video not found or private via YouTube Data API v3",
        }, {"videos_response": video_resp}

    item = items[0]
    snippet = item.get("snippet") or {}
    content_details = item.get("contentDetails") or {}
    status = item.get("status") or {}
    statistics = item.get("statistics") or {}

    duration_seconds = parse_iso8601_duration(content_details.get("duration"))
    declared_lang = snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage")

    caption_flag = str(content_details.get("caption", "")).lower()
    manual_captions: list[str] = []
    auto_captions: list[str] = []
    warnings: list[str] = []
    captions_resp: dict[str, Any] | None = None

    try:
        captions_url = "https://www.googleapis.com/youtube/v3/captions?" + urlencode(
            {"part": "snippet", "videoId": video_id, "key": api_key}
        )
        captions_resp = getter(captions_url)
        for track in captions_resp.get("items") or []:
            track_snippet = track.get("snippet") or {}
            lang = track_snippet.get("language")
            track_kind = track_snippet.get("trackKind")
            if lang:
                if track_kind == "ASR":
                    auto_captions.append(lang)
                else:
                    manual_captions.append(lang)
    except (HTTPError, URLError, Exception) as cap_exc:
        warnings.append(f"captions.list unavailable: {cap_exc}")

    if manual_captions or auto_captions or caption_flag == "true":
        caption_available = "true"
    elif caption_flag == "false":
        caption_available = "false"
    else:
        caption_available = "unknown"

    view_count_raw = statistics.get("viewCount")
    view_count = int(view_count_raw) if isinstance(view_count_raw, str) and view_count_raw.isdigit() else None

    parsed = {
        "fetch_status": "ok",
        "fetch_error": None,
        "title": snippet.get("title"),
        "channel_name": snippet.get("channelTitle"),
        "channel_id": snippet.get("channelId"),
        "channel_url": (
            f"https://www.youtube.com/channel/{snippet['channelId']}" if snippet.get("channelId") else None
        ),
        "description": snippet.get("description"),
        "published_at": snippet.get("publishedAt"),
        "duration_seconds": duration_seconds,
        "declared_audio_language": declared_lang,
        "caption_available": caption_available,
        "manual_caption_languages": sorted(set(manual_captions)),
        "auto_caption_languages": sorted(set(auto_captions)),
        "availability": status.get("privacyStatus"),
        "view_count": view_count,
        "warnings": warnings,
    }
    raw_payload = {"videos_response": item, "captions_response": captions_resp}
    return parsed, raw_payload


class _WarningCaptureLogger:
    """Logger for yt-dlp that suppresses stdout noise while capturing warnings."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def debug(self, msg: str) -> None:
        return

    def info(self, msg: str) -> None:
        return

    def warning(self, msg: str) -> None:
        self.warnings.append(str(msg))

    def error(self, msg: str) -> None:
        return


def fetch_metadata_via_ytdlp(canonical_url: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch video metadata via yt-dlp in strict metadata-only mode."""
    import yt_dlp  # imported lazily so unit tests can run without yt-dlp if needed

    logger = _WarningCaptureLogger()
    ydl_opts = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": False,
        "ignoreerrors": False,
        "extract_flat": False,
        "writesubtitles": False,
        "writeautomaticsub": False,
        "noplaylist": True,
        "geo_bypass": False,
        "logger": logger,
        "socket_timeout": 25,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
    except Exception as exc:
        status, err_msg = classify_fetch_error(exc)
        return {
            "fetch_status": status,
            "fetch_error": err_msg,
            "warnings": logger.warnings,
        }, {"error": err_msg, "warnings": logger.warnings}

    if not isinstance(info, dict):
        return {
            "fetch_status": "error",
            "fetch_error": "yt-dlp returned empty metadata payload",
            "warnings": logger.warnings,
        }, {"error": "empty_payload", "warnings": logger.warnings}

    subtitles = info.get("subtitles") or {}
    auto_captions_raw = info.get("automatic_captions") or {}
    manual_langs = sorted(k for k in subtitles.keys() if k != "live_chat")
    auto_langs = sorted(k for k in auto_captions_raw.keys() if k != "live_chat")

    if manual_langs or auto_langs:
        caption_available = "true"
    else:
        caption_available = "false"

    duration_raw = info.get("duration")
    duration_seconds = int(duration_raw) if isinstance(duration_raw, (int, float)) else None
    declared_lang = extract_ytdlp_declared_language(info)

    # Keep raw metadata compact and audit-safe (drop huge per-format stream URLs/manifests)
    compact_raw = {
        "id": info.get("id"),
        "webpage_url": info.get("webpage_url"),
        "title": info.get("title"),
        "channel": info.get("channel"),
        "channel_id": info.get("channel_id"),
        "channel_url": info.get("channel_url"),
        "uploader": info.get("uploader"),
        "uploader_id": info.get("uploader_id"),
        "upload_date": info.get("upload_date"),
        "timestamp": info.get("timestamp"),
        "release_timestamp": info.get("release_timestamp"),
        "duration": info.get("duration"),
        "duration_string": info.get("duration_string"),
        "language": info.get("language"),
        "availability": info.get("availability"),
        "live_status": info.get("live_status"),
        "age_limit": info.get("age_limit"),
        "view_count": info.get("view_count"),
        "like_count": info.get("like_count"),
        "categories": info.get("categories"),
        "tags": info.get("tags"),
        "description": info.get("description"),
        "manual_subtitle_languages": manual_langs,
        "automatic_caption_languages": auto_langs,
        "automatic_caption_tracks_summary": {
            lang: [
                {"ext": item.get("ext"), "name": item.get("name")}
                for item in (tracks[:3] if isinstance(tracks, list) else [])
                if isinstance(item, dict)
            ]
            for lang, tracks in auto_captions_raw.items()
            if lang != "live_chat" and (lang.endswith("-orig") or lang in {"en", "hi"})
        },
        "extractor": info.get("extractor"),
        "extractor_key": info.get("extractor_key"),
    }

    parsed = {
        "fetch_status": "ok",
        "fetch_error": None,
        "title": info.get("title"),
        "channel_name": info.get("channel") or info.get("uploader"),
        "channel_id": info.get("channel_id") or info.get("uploader_id"),
        "channel_url": info.get("channel_url") or info.get("uploader_url"),
        "description": info.get("description"),
        "published_at": normalize_ytdlp_published_date(info),
        "duration_seconds": duration_seconds,
        "declared_audio_language": declared_lang,
        "caption_available": caption_available,
        "manual_caption_languages": manual_langs,
        "auto_caption_languages": auto_langs,
        "availability": info.get("availability"),
        "view_count": info.get("view_count"),
        "warnings": logger.warnings,
    }
    return parsed, compact_raw


CSV_COLUMNS = [
    "row_number",
    "input_url",
    "url_valid",
    "url_format",
    "video_id",
    "canonical_url",
    "is_duplicate",
    "duplicate_of_row",
    "retrieval_method",
    "fetch_status",
    "fetch_error",
    "title",
    "channel_name",
    "channel_id",
    "channel_url",
    "published_at",
    "duration_seconds",
    "duration_hms",
    "declared_audio_language",
    "caption_available",
    "manual_caption_languages",
    "auto_caption_languages_count",
    "auto_caption_languages_sample",
    "provisional_language",
    "language_classification_status",
    "provisional_destination",
    "destination_classification_status",
    "availability",
    "view_count",
    "description",
    "fetched_at",
]


def record_to_csv_row(rec: EnrichedVideoRecord) -> dict[str, Any]:
    """Convert EnrichedVideoRecord into a flat CSV-ready dictionary."""
    priority_auto = [lang for lang in rec.auto_caption_languages if lang.endswith("-orig") or lang in {"en", "hi"}]
    remaining_auto = [lang for lang in rec.auto_caption_languages if lang not in priority_auto]
    auto_sample = (priority_auto + remaining_auto)[:10]
    return {
        "row_number": rec.row_number,
        "input_url": rec.input_url,
        "url_valid": rec.url_valid,
        "url_format": rec.url_format,
        "video_id": rec.video_id or "",
        "canonical_url": rec.canonical_url or "",
        "is_duplicate": rec.is_duplicate,
        "duplicate_of_row": rec.duplicate_of_row if rec.duplicate_of_row is not None else "",
        "retrieval_method": rec.retrieval_method,
        "fetch_status": rec.fetch_status,
        "fetch_error": rec.fetch_error or "",
        "title": rec.title or "",
        "channel_name": rec.channel_name or "",
        "channel_id": rec.channel_id or "",
        "channel_url": rec.channel_url or "",
        "published_at": rec.published_at or "",
        "duration_seconds": rec.duration_seconds if rec.duration_seconds is not None else "",
        "duration_hms": rec.duration_hms or "",
        "declared_audio_language": rec.declared_audio_language or "",
        "caption_available": rec.caption_available,
        "manual_caption_languages": "|".join(rec.manual_caption_languages),
        "auto_caption_languages_count": len(rec.auto_caption_languages),
        "auto_caption_languages_sample": "|".join(auto_sample),
        "provisional_language": rec.provisional_language,
        "language_classification_status": rec.language_classification_status,
        "provisional_destination": rec.provisional_destination,
        "destination_classification_status": rec.destination_classification_status,
        "availability": rec.availability or "",
        "view_count": rec.view_count if rec.view_count is not None else "",
        "description": rec.description or "",
        "fetched_at": rec.fetched_at,
    }


def enrich_videos(
    input_path: Path,
    fetcher: Callable[[str], tuple[dict[str, Any], dict[str, Any]]] | None = None,
    sleep_seconds: float = 0.25,
) -> tuple[list[EnrichedVideoRecord], dict[str, Any]]:
    """Run validation, deduplication, and metadata enrichment for all URLs in input_path."""
    api_key, api_env_name = get_configured_youtube_api_key()
    if fetcher is not None:
        retrieval_method = "custom_fetcher"
    elif api_key:
        retrieval_method = "youtube_data_api_v3"
    else:
        retrieval_method = "yt_dlp_metadata_only"

    validated = load_and_validate_urls(input_path)
    records: list[EnrichedVideoRecord] = []
    raw_by_video_id: dict[str, dict[str, Any]] = {}
    parsed_cache_by_video_id: dict[str, dict[str, Any]] = {}

    for item in validated:
        now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not item.url_valid or not item.video_id or not item.canonical_url:
            records.append(
                EnrichedVideoRecord(
                    row_number=item.row_number,
                    input_url=item.input_url,
                    url_valid=False,
                    url_format=item.url_format,
                    video_id=item.video_id,
                    canonical_url=item.canonical_url,
                    is_duplicate=False,
                    duplicate_of_row=None,
                    retrieval_method="none_invalid_url",
                    fetch_status="invalid_url",
                    fetch_error=item.validation_error,
                    fetched_at=now_iso,
                )
            )
            continue

        if item.video_id in parsed_cache_by_video_id:
            parsed = parsed_cache_by_video_id[item.video_id]
            method_used = f"{retrieval_method} (reused_for_duplicate)"
        else:
            if fetcher is not None:
                parsed, raw_payload = fetcher(item.video_id)
            elif api_key:
                parsed, raw_payload = fetch_metadata_via_youtube_api(item.video_id, api_key)
            else:
                parsed, raw_payload = fetch_metadata_via_ytdlp(item.canonical_url)

            parsed_cache_by_video_id[item.video_id] = parsed
            raw_by_video_id[item.video_id] = {
                "video_id": item.video_id,
                "canonical_url": item.canonical_url,
                "first_seen_row": item.row_number,
                "retrieval_method": retrieval_method,
                "fetched_at": now_iso,
                "fetch_status": parsed.get("fetch_status"),
                "fetch_error": parsed.get("fetch_error"),
                "raw": raw_payload,
            }
            method_used = retrieval_method
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        manual_caps = parsed.get("manual_caption_languages") or []
        auto_caps = parsed.get("auto_caption_languages") or []
        declared_lang = parsed.get("declared_audio_language")
        title = parsed.get("title")
        description = parsed.get("description")
        duration_seconds = parsed.get("duration_seconds")

        prov_lang, lang_status = classify_provisional_language(
            declared_audio_language=declared_lang,
            manual_captions=manual_caps,
            auto_captions=auto_caps,
            title=title,
            description=description,
        )
        prov_dest, dest_status = classify_provisional_destination(
            title=title,
            description=description,
        )

        records.append(
            EnrichedVideoRecord(
                row_number=item.row_number,
                input_url=item.input_url,
                url_valid=True,
                url_format=item.url_format,
                video_id=item.video_id,
                canonical_url=item.canonical_url,
                is_duplicate=item.is_duplicate,
                duplicate_of_row=item.duplicate_of_row,
                retrieval_method=method_used,
                fetch_status=str(parsed.get("fetch_status") or "error"),
                fetch_error=parsed.get("fetch_error"),
                title=title,
                channel_name=parsed.get("channel_name"),
                channel_id=parsed.get("channel_id"),
                channel_url=parsed.get("channel_url"),
                description=description,
                published_at=parsed.get("published_at"),
                duration_seconds=duration_seconds,
                duration_hms=format_duration_hms(duration_seconds),
                declared_audio_language=declared_lang,
                caption_available=str(parsed.get("caption_available") or "unknown"),
                manual_caption_languages=manual_caps,
                auto_caption_languages=auto_caps,
                provisional_language=prov_lang,
                language_classification_status=lang_status,
                provisional_destination=prov_dest,
                destination_classification_status=dest_status,
                availability=parsed.get("availability"),
                view_count=parsed.get("view_count"),
                fetched_at=now_iso,
                warnings=list(parsed.get("warnings") or []),
            )
        )

    run_metadata = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_file": str(input_path.as_posix()),
        "retrieval_method": retrieval_method,
        "youtube_api_key_configured": bool(api_key),
        "youtube_api_key_env_var": api_env_name,
        "total_input_rows": len(records),
        "valid_url_rows": sum(1 for r in records if r.url_valid),
        "invalid_url_rows": sum(1 for r in records if not r.url_valid),
        "duplicate_rows": sum(1 for r in records if r.is_duplicate),
        "unique_valid_video_ids": len(raw_by_video_id),
        "provenance": {
            "source_id": "youtube_public_metadata",
            "access_method": retrieval_method,
            "full_video_downloaded": False,
            "restriction_bypass_used": False,
            "policy_reference": "tripzy-docs ADR 0005 / data-sources.md",
        },
        "videos": list(raw_by_video_id.values()),
        "rows": [asdict(r) for r in records],
    }
    return records, run_metadata


def write_csv(records: list[EnrichedVideoRecord], output_csv: Path) -> None:
    """Write enriched metadata records to CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(record_to_csv_row(rec))


def write_raw_json(raw_payload: dict[str, Any], output_json: Path) -> None:
    """Write raw metadata and provenance payload to JSON."""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(raw_payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _md_escape(val: str | None, max_len: int = 80) -> str:
    text = (val or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def generate_validation_report(
    records: list[EnrichedVideoRecord],
    run_metadata: dict[str, Any],
    output_report: Path,
) -> None:
    """Generate metadata_validation_report.md summarizing dataset quality and readiness."""
    output_report.parent.mkdir(parents=True, exist_ok=True)

    unique_records = [r for r in records if r.url_valid and not r.is_duplicate]
    ok_records = [r for r in unique_records if r.fetch_status == "ok"]
    failed_records = [r for r in unique_records if r.fetch_status != "ok"]
    invalid_records = [r for r in records if not r.url_valid]
    duplicate_records = [r for r in records if r.is_duplicate]

    url_formats = Counter(r.url_format for r in records)
    fetch_statuses = Counter(r.fetch_status for r in unique_records)
    caption_counts = Counter(r.caption_available for r in ok_records)
    manual_caption_ok = sum(1 for r in ok_records if r.manual_caption_languages)
    auto_caption_ok = sum(1 for r in ok_records if r.auto_caption_languages)
    declared_lang_counts = Counter(r.declared_audio_language or "undeclared" for r in ok_records)
    prov_lang_counts = Counter(r.provisional_language for r in ok_records)
    prov_dest_counts = Counter(r.provisional_destination for r in ok_records)

    durations = [r.duration_seconds for r in ok_records if r.duration_seconds is not None]
    shorts_count = sum(1 for d in durations if d <= 90)
    medium_count = sum(1 for d in durations if 90 < d <= 900)
    long_count = sum(1 for d in durations if d > 900)

    # Identify smoke-test candidates: ok status, non-zero duration, captions available, ideally diverse lengths/languages
    smoke_candidates = [r for r in ok_records if r.caption_available == "true" and (r.duration_seconds or 0) >= 60]
    # Pick up to 5 diverse candidates (prioritizing manual captions, declared language, or varied channels)
    selected_smoke: list[EnrichedVideoRecord] = []
    seen_channels: set[str] = set()
    prioritized = sorted(
        smoke_candidates,
        key=lambda r: (
            0 if r.manual_caption_languages else 1,
            0 if r.declared_audio_language else 1,
            0 if r.provisional_destination != "uncertain" else 1,
            r.row_number,
        ),
    )
    for cand in prioritized:
        ch = (cand.channel_name or "").lower()
        if ch not in seen_channels or len(prioritized) <= 5:
            selected_smoke.append(cand)
            seen_channels.add(ch)
        if len(selected_smoke) >= 5:
            break
    if len(selected_smoke) < 5:
        for cand in prioritized:
            if cand not in selected_smoke:
                selected_smoke.append(cand)
            if len(selected_smoke) >= 5:
                break

    ready_for_smoke_test = len(selected_smoke) >= 5 and len(ok_records) >= 5

    lines: list[str] = [
        "# YouTube Travel RAG POC — Metadata Validation Report",
        "",
        f"- **Generated at (UTC):** `{run_metadata['generated_at']}`",
        f"- **Input file:** `{run_metadata['input_file']}`",
        f"- **Retrieval method:** `{run_metadata['retrieval_method']}`",
        f"- **YouTube Data API key configured:** `{run_metadata['youtube_api_key_configured']}`",
        "- **Video downloads performed:** `False` (strict metadata-only extraction)",
        "- **Restriction/auth bypasses used:** `False`",
        "",
        "## 1. Summary Metrics",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Total input rows | {len(records)} |",
        f"| Valid URL rows | {run_metadata['valid_url_rows']} |",
        f"| Invalid URL rows | {len(invalid_records)} |",
        f"| Duplicate video ID rows | {len(duplicate_records)} |",
        f"| Unique valid video IDs | {len(unique_records)} |",
        f"| Metadata fetched (`ok`) | {len(ok_records)} |",
        f"| Metadata failed / restricted | {len(failed_records)} |",
        f"| Captions available (`true`) among `ok` | {caption_counts.get('true', 0)} |",
        f"| Manual/creator subtitles present | {manual_caption_ok} |",
        f"| Auto-generated captions present | {auto_caption_ok} |",
        "",
        "## 2. URL Format & Fetch Status Breakdown",
        "",
        "### URL Formats",
        "",
        "| URL Format | Count |",
        "|---|---:|",
    ]
    for fmt, cnt in sorted(url_formats.items()):
        lines.append(f"| `{fmt}` | {cnt} |")

    lines.extend(
        [
            "",
            "### Fetch Status (Unique Valid Video IDs)",
            "",
            "| Status | Count |",
            "|---|---:|",
        ]
    )
    for st, cnt in sorted(fetch_statuses.items()):
        lines.append(f"| `{st}` | {cnt} |")

    if invalid_records:
        lines.extend(
            [
                "",
                "### Invalid URLs",
                "",
                "| Row | Input URL | Reason |",
                "|---:|---|---|",
            ]
        )
        for rec in invalid_records:
            lines.append(
                f"| {rec.row_number} | `{_md_escape(rec.input_url, 60)}` | {_md_escape(rec.fetch_error, 80)} |"
            )

    if duplicate_records:
        lines.extend(
            [
                "",
                "### Duplicate Video IDs",
                "",
                "| Row | Video ID | Duplicate of Row | Input URL |",
                "|---:|---|---:|---|",
            ]
        )
        for rec in duplicate_records:
            lines.append(
                f"| {rec.row_number} | `{rec.video_id}` | {rec.duplicate_of_row} | `{_md_escape(rec.input_url, 60)}` |"
            )

    if failed_records:
        lines.extend(
            [
                "",
                "### Failed or Restricted Videos",
                "",
                "| Row | Video ID | Status | Error |",
                "|---:|---|---|---|",
            ]
        )
        for rec in failed_records:
            lines.append(
                f"| {rec.row_number} | `{rec.video_id}` | `{rec.fetch_status}` | {_md_escape(rec.fetch_error, 100)} |"
            )

    lines.extend(
        [
            "",
            "## 3. Duration, Language & Destination Coverage (Provisional)",
            "",
            "> **Note:** Language and destination fields below are **provisional** metadata-only classifications. Uncertain cases remain explicitly labeled `uncertain` until transcript inspection.",
            "",
            "### Duration Distribution (`ok` videos)",
            "",
            f"- **Short / Shorts-length (`<= 90s`):** {shorts_count}",
            f"- **Medium (`91s - 15m`):** {medium_count}",
            f"- **Long (`> 15m`):** {long_count}",
        ]
    )
    if durations:
        lines.append(
            f"- **Min / Median / Max duration:** {format_duration_hms(min(durations))} / "
            f"{format_duration_hms(sorted(durations)[len(durations) // 2])} / {format_duration_hms(max(durations))}"
        )

    lines.extend(
        [
            "",
            "### Declared Audio Language (`ok` videos)",
            "",
            "| Declared Audio Language | Count |",
            "|---|---:|",
        ]
    )
    for lang, cnt in declared_lang_counts.most_common():
        lines.append(f"| `{lang}` | {cnt} |")

    lines.extend(
        [
            "",
            "### Provisional Language Classification (`ok` videos)",
            "",
            "| Provisional Language | Count |",
            "|---|---:|",
        ]
    )
    for lang, cnt in prov_lang_counts.most_common():
        lines.append(f"| `{lang}` | {cnt} |")

    lines.extend(
        [
            "",
            "### Provisional Destination Classification (`ok` videos)",
            "",
            "| Provisional Destination | Count |",
            "|---|---:|",
        ]
    )
    for dest, cnt in prov_dest_counts.most_common():
        lines.append(f"| `{dest}` | {cnt} |")

    lines.extend(
        [
            "",
            "## 4. Field Completeness (`ok` Unique Videos)",
            "",
            "| Field | Populated | Total `ok` |",
            "|---|---:|---:|",
            f"| `title` | {sum(1 for r in ok_records if r.title)} | {len(ok_records)} |",
            f"| `channel_name` | {sum(1 for r in ok_records if r.channel_name)} | {len(ok_records)} |",
            f"| `description` | {sum(1 for r in ok_records if r.description)} | {len(ok_records)} |",
            f"| `published_at` | {sum(1 for r in ok_records if r.published_at)} | {len(ok_records)} |",
            f"| `duration_seconds` | {sum(1 for r in ok_records if r.duration_seconds is not None)} | {len(ok_records)} |",
            f"| `declared_audio_language` | {sum(1 for r in ok_records if r.declared_audio_language)} | {len(ok_records)} |",
            f"| `caption_available == true` | {caption_counts.get('true', 0)} | {len(ok_records)} |",
            "",
            "## 5. Readiness for Five-Video Transcript Smoke Test",
            "",
            f"- **Ready for 5-video transcript smoke test:** `{'YES' if ready_for_smoke_test else 'NO'}`",
            f"- **Eligible smoke-test pool (`ok`, `caption_available == true`, `duration >= 60s`):** {len(smoke_candidates)} videos",
            "",
        ]
    )

    if selected_smoke:
        lines.extend(
            [
                "### Recommended 5-Video Smoke Test Set",
                "",
                "| Row | Video ID | Channel | Duration | Manual Captions | Declared Lang | Provisional Dest | Title |",
                "|---:|---|---|---:|---|---|---|---|",
            ]
        )
        for rec in selected_smoke:
            man = ", ".join(rec.manual_caption_languages[:3]) if rec.manual_caption_languages else "none (auto only)"
            lines.append(
                f"| {rec.row_number} | `{rec.video_id}` | {_md_escape(rec.channel_name, 28)} | "
                f"{rec.duration_hms or ''} | `{man}` | `{rec.declared_audio_language or 'undeclared'}` | "
                f"{_md_escape(rec.provisional_destination, 25)} | {_md_escape(rec.title, 45)} |"
            )

    lines.extend(
        [
            "",
            "## 6. Inventory Table (All 50 Input Rows)",
            "",
            "| Row | Video ID | Dup | Status | Duration | Captions | Declared Lang | Provisional Dest | Channel | Title |",
            "|---:|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for rec in records:
        dup_str = f"dup#{rec.duplicate_of_row}" if rec.is_duplicate else "no"
        lines.append(
            f"| {rec.row_number} | `{rec.video_id or '-'}` | {dup_str} | `{rec.fetch_status}` | "
            f"{rec.duration_hms or '-'} | `{rec.caption_available}` | `{rec.declared_audio_language or 'undeclared'}` | "
            f"{_md_escape(rec.provisional_destination, 22)} | {_md_escape(rec.channel_name, 22)} | {_md_escape(rec.title, 38)} |"
        )

    output_report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="YouTube Travel RAG POC — Metadata Enrichment")
    base_dir = Path(__file__).resolve().parent.parent
    parser.add_argument("--input", type=Path, default=base_dir / "input" / "videos.txt")
    parser.add_argument("--csv-out", type=Path, default=base_dir / "metadata" / "videos.csv")
    parser.add_argument("--json-out", type=Path, default=base_dir / "metadata" / "raw_metadata.json")
    parser.add_argument(
        "--report-out",
        type=Path,
        default=base_dir / "reports" / "metadata_validation_report.md",
    )
    parser.add_argument("--sleep", type=float, default=0.25, help="Delay between unique video metadata fetches")
    args = parser.parse_args(argv)

    records, raw_metadata = enrich_videos(args.input, sleep_seconds=args.sleep)
    write_csv(records, args.csv_out)
    write_raw_json(raw_metadata, args.json_out)
    generate_validation_report(records, raw_metadata, args.report_out)

    ok_count = sum(1 for r in records if r.fetch_status == "ok" and not r.is_duplicate)
    print(
        f"Processed {len(records)} rows "
        f"({raw_metadata['unique_valid_video_ids']} unique valid IDs, "
        f"{raw_metadata['duplicate_rows']} duplicates, "
        f"{raw_metadata['invalid_url_rows']} invalid URLs, "
        f"{ok_count} fetched ok via {raw_metadata['retrieval_method']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
