"""Unit tests for metadata enrichment URL validation, deduplication, and helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metadata_enrichment import (
    classify_provisional_destination,
    classify_provisional_language,
    enrich_videos,
    format_duration_hms,
    load_and_validate_urls,
    normalize_ytdlp_published_date,
    parse_iso8601_duration,
    validate_and_parse_youtube_url,
)


def test_validate_and_parse_supported_youtube_urls() -> None:
    cases = [
        ("https://youtu.be/gTqKCeiGSbk", "youtu.be", "gTqKCeiGSbk"),
        ("https://www.youtube.com/watch?v=fGhad-h0Gns&t=42s", "watch", "fGhad-h0Gns"),
        ("https://youtube.com/shorts/xUphsn5b1w8?feature=share", "shorts", "xUphsn5b1w8"),
        ("https://www.youtube.com/live/vpPKCvcgDIY", "live", "vpPKCvcgDIY"),
        ("https://www.youtube.com/embed/1ofs5-YmAu8", "embed", "1ofs5-YmAu8"),
    ]
    for idx, (url, expected_fmt, expected_id) in enumerate(cases, start=1):
        res = validate_and_parse_youtube_url(url, idx)
        assert res.url_valid is True
        assert res.url_format == expected_fmt
        assert res.video_id == expected_id
        assert res.canonical_url == f"https://www.youtube.com/watch?v={expected_id}"


def test_validate_rejects_invalid_urls() -> None:
    bad_cases = [
        "",
        "ftp://youtu.be/gTqKCeiGSbk",
        "https://vimeo.com/123456789",
        "https://youtu.be/shortid",
        "https://www.youtube.com/channel/UC123456",
    ]
    for idx, bad in enumerate(bad_cases, start=1):
        res = validate_and_parse_youtube_url(bad, idx)
        assert res.url_valid is False
        assert res.video_id is None


def test_duplicate_detection_across_url_formats(tmp_path: Path) -> None:
    input_file = tmp_path / "videos.txt"
    input_file.write_text(
        "\n".join(
            [
                "https://youtu.be/gTqKCeiGSbk",
                "https://www.youtube.com/watch?v=gTqKCeiGSbk",
                "https://youtu.be/fGhad-h0Gns",
            ]
        ),
        encoding="utf-8",
    )
    results = load_and_validate_urls(input_file)
    assert len(results) == 3
    assert results[0].is_duplicate is False
    assert results[1].is_duplicate is True
    assert results[1].duplicate_of_row == 1
    assert results[2].is_duplicate is False


def test_duration_and_date_helpers() -> None:
    assert parse_iso8601_duration("PT1H2M3S") == 3723
    assert parse_iso8601_duration("PT15M") == 900
    assert format_duration_hms(3723) == "1:02:03"
    assert format_duration_hms(125) == "2:05"
    assert normalize_ytdlp_published_date({"upload_date": "20260415"}) == "2026-04-15"
    assert normalize_ytdlp_published_date({"timestamp": 1700000000}) == "2023-11-14T22:13:20Z"


def test_provisional_classifications_stay_uncertain_when_ambiguous() -> None:
    lang, lang_status = classify_provisional_language(
        declared_audio_language=None,
        manual_captions=[],
        auto_captions=["en", "hi", "fr", "es"],
        title="My Travel Vlog 2026",
        description="Amazing trip!",
    )
    assert "uncertain" in lang
    assert lang_status == "provisional"

    dest, dest_status = classify_provisional_destination(
        title="Best Weekend Trip Ever!",
        description="No city mentioned here.",
    )
    assert dest == "uncertain"
    assert dest_status == "provisional"

    dest2, _ = classify_provisional_destination(
        title="3 Days in Jaipur & Udaipur",
        description="",
    )
    assert "Jaipur" in dest2 and "Udaipur" in dest2


def test_enrich_videos_with_mock_fetcher(tmp_path: Path) -> None:
    input_file = tmp_path / "videos.txt"
    input_file.write_text(
        "\n".join(
            [
                "https://youtu.be/gTqKCeiGSbk",
                "https://www.youtube.com/watch?v=gTqKCeiGSbk",
                "https://example.com/not-youtube",
            ]
        ),
        encoding="utf-8",
    )

    calls: list[str] = []

    def mock_fetcher(video_id: str) -> tuple[dict, dict]:
        calls.append(video_id)
        return (
            {
                "fetch_status": "ok",
                "fetch_error": None,
                "title": "Goa 4 Days Travel Guide",
                "channel_name": "Test Channel",
                "channel_id": "UC_TEST",
                "channel_url": "https://www.youtube.com/channel/UC_TEST",
                "description": "Visiting North Goa and South Goa.",
                "published_at": "2025-11-01",
                "duration_seconds": 612,
                "declared_audio_language": "en",
                "caption_available": "true",
                "manual_caption_languages": ["en"],
                "auto_caption_languages": ["en", "hi"],
                "availability": "public",
                "view_count": 12345,
                "warnings": [],
            },
            {"id": video_id},
        )

    records, raw_meta = enrich_videos(input_file, fetcher=mock_fetcher, sleep_seconds=0)
    assert len(calls) == 1  # duplicate reused cached result
    assert len(records) == 3
    assert records[0].fetch_status == "ok"
    assert records[0].provisional_destination == "Goa"
    assert records[1].is_duplicate is True
    assert records[1].duplicate_of_row == 1
    assert records[2].fetch_status == "invalid_url"
    assert raw_meta["duplicate_rows"] == 1
    assert raw_meta["invalid_url_rows"] == 1
    assert json.loads(json.dumps(raw_meta))["unique_valid_video_ids"] == 1
