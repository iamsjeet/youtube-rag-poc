"""Unit tests for evidence validation, metric reconciliation, and error classification."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evidence_validator import (
    check_audio_evidence_against_transcript,
    parse_timestamp_seconds,
    validate_analysis,
)


def test_parse_timestamp_seconds() -> None:
    assert parse_timestamp_seconds("00:00") == 0
    assert parse_timestamp_seconds("11:50") == 710
    assert parse_timestamp_seconds("1:02:03") == 3723
    assert parse_timestamp_seconds(None) is None


def test_bollywood_studios_flagged_as_generic_needs_review() -> None:
    analysis = {
        "video_id": "0WOAd9cdAUA",
        "transcript": [
            {
                "start_timestamp": "10:43",
                "end_timestamp": "12:41",
                "text": "When I arrived in Mumbai, I visited the Bollywood studios to film dancers.",
                "language": "en",
            }
        ],
        "poi_candidates": [
            {
                "name": "Bollywood Studios",
                "location": "Mumbai",
                "category": "studio",
                "evidence": [
                    {
                        "timestamp": "11:50",
                        "evidence_type": "audio",
                        "excerpt_or_description": "Creator describes visiting Bollywood studios in Mumbai.",
                    }
                ],
            }
        ],
        "destination_candidates": ["Mumbai", "Vadodara"],
    }
    res = validate_analysis(analysis)
    assert res["pois_needing_review"] == 1
    poi = res["poi_validation"][0]
    assert poi["verification_status"] == "needs_review"
    assert "generic_or_unqualified_poi_name" in poi["flags"]
    assert res["destination_validation"][0]["visit_confirmed"] is False
    assert res["destination_validation"][1]["verification_status"] == "not_found_in_transcript_needs_review"


def test_audio_evidence_missing_from_transcript_is_flagged() -> None:
    chk = check_audio_evidence_against_transcript(
        poi_name="Secret Waterfall",
        evidence_ts="05:00",
        excerpt="Narrator praises Secret Waterfall entry fee.",
        transcript_segments=[
            {
                "start_timestamp": "04:00",
                "end_timestamp": "06:00",
                "text": "We walked through the main market and drank tea.",
                "language": "en",
            }
        ],
    )
    assert chk["match_status"] == "not_found_in_transcript"
    assert chk["exact_name_in_transcript"] is False


def test_cross_script_hindi_poi_marked_for_review() -> None:
    chk = check_audio_evidence_against_transcript(
        poi_name="Omkareshwar Temple",
        evidence_ts="02:30",
        excerpt="Host describes reaching Omkareshwar Temple in Ukhimath.",
        transcript_segments=[
            {
                "start_timestamp": "02:00",
                "end_timestamp": "04:00",
                "text": "शाम होते-होते हम उखीमठ पहुंचे और ओंकारेश्वर मंदिर के दर्शन किए।",
                "language": "mixed",
            }
        ],
    )
    assert chk["cross_script_check_needed"] is True
    assert chk["match_status"] == "needs_cross_script_review"
