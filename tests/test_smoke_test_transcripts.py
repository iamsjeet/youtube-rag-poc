"""Unit tests for the authorization-gated five-video smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.smoke_test_transcripts import (
    detect_preferred_original_tracks,
    evaluate_authorization,
    parse_caption_file_segments,
    run_local_markitdown_fixture_check,
)


def test_authorization_gate_blocks_without_both_permissions(tmp_path: Path) -> None:
    licensed = tmp_path / "licensed_captions"
    decision = evaluate_authorization("6yCFruBXyMw", licensed)
    assert decision.automated_retrieval_allowed is False
    assert decision.creator_permission_status == "not_established"
    assert decision.youtube_access_authorization_status == "not_established"
    assert decision.local_caption_files_found == []

    # Even if only creator permission is granted, unofficial automated scraping remains blocked
    partial = evaluate_authorization(
        "6yCFruBXyMw",
        licensed,
        manifest={"6yCFruBXyMw": {"creator_permission_status": "granted"}},
    )
    assert partial.automated_retrieval_allowed is False


def test_preferred_original_tracks_do_not_substitute_en_for_hindi() -> None:
    hi_tracks = detect_preferred_original_tracks("hi")
    assert "hi" in hi_tracks and "hi-orig" in hi_tracks
    assert "en" not in hi_tracks and "en-IN" not in hi_tracks

    en_tracks = detect_preferred_original_tracks("en-US")
    assert "en" in en_tracks and "en-orig" in en_tracks
    assert "hi" not in en_tracks


def test_parse_srt_preserves_timestamps_devanagari_and_code_switching(tmp_path: Path) -> None:
    srt_file = tmp_path / "sample.srt"
    srt_file.write_text(
        "1\n"
        "00:00:01,500 --> 00:00:04,250\n"
        "आज हम Jaipur के Hawa Mahal जा रहे हैं।\n\n"
        "2\n"
        "00:00:05,000 --> 00:00:08,500\n"
        "Best sunrise view milta hai yahan.\n",
        encoding="utf-8",
    )
    segments = parse_caption_file_segments(
        srt_file,
        language_code="hi",
        origin="creator_provided",
        is_generated=False,
    )
    assert len(segments) == 2
    assert segments[0]["start"] == 1.5
    assert segments[0]["duration"] == 2.75
    assert segments[0]["language_code"] == "hi"
    assert segments[0]["origin"] == "creator_provided"
    assert segments[0]["is_generated"] is False
    assert "Jaipur" in segments[0]["text"]
    assert "Hawa Mahal" in segments[0]["text"]
    assert "sunrise" in segments[1]["text"]


def test_local_markitdown_offline_fixture_preserves_hindi_and_english() -> None:
    result = run_local_markitdown_fixture_check()
    assert result["conversion_succeeded"] is True
    assert result["preserves_devanagari"] is True
    assert result["preserves_english_place_names"] is True
    assert result["preserves_hinglish_latin"] is True
    assert result["preserves_srt_timestamp_lines"] is True
