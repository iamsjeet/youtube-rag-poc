"""Unit tests for the five-video MarkItDown vs Gemini Interactions API pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.five_video_experiment import (
    DEFAULT_GEMINI_MODEL,
    build_gemini_prompt,
    extract_usage_dict,
    parse_json_response,
    run_approach_a_markitdown_local,
    run_approach_b_gemini,
)


def test_default_model_is_gemini_helium() -> None:
    assert DEFAULT_GEMINI_MODEL == "gemini-helium"


def test_parse_json_response_strips_code_fences() -> None:
    raw = '```json\n{"video_id": "0WOAd9cdAUA", "primary_language": "en"}\n```'
    parsed = parse_json_response(raw)
    assert parsed["video_id"] == "0WOAd9cdAUA"
    assert parsed["primary_language"] == "en"


def test_extract_usage_dict_reads_interaction_usage_fields() -> None:
    class FakeUsage:
        total_input_tokens = 1200
        total_output_tokens = 450
        total_thought_tokens = 100
        total_tokens = 1750
        total_audio_video_seconds = 60

    usage = extract_usage_dict(FakeUsage())
    assert usage is not None
    assert usage["total_input_tokens"] == 1200
    assert usage["total_output_tokens"] == 450
    assert usage["total_tokens"] == 1750


def test_build_gemini_prompt_contains_core_requirements() -> None:
    prompt = build_gemini_prompt(
        {
            "video_id": "6yCFruBXyMw",
            "canonical_url": "https://www.youtube.com/watch?v=6yCFruBXyMw",
            "title": "Kedarnath",
            "declared_audio_language": "hi",
        }
    )
    assert "Devanagari" in prompt
    assert "ai_generated_transcript" in prompt
    assert "frame_annotations" in prompt
    assert "poi_candidates" in prompt


def test_approach_a_records_not_available_without_local_files(tmp_path: Path) -> None:
    videos = [
        {
            "video_id": "HWGzQlrJOqM",
            "canonical_url": "https://www.youtube.com/watch?v=HWGzQlrJOqM",
            "title": "Top 10 Places",
            "declared_audio_language": "en-US",
        }
    ]
    res = run_approach_a_markitdown_local(videos, tmp_path)
    assert res[0]["status"] == "not_available"
    assert not (tmp_path / "transcripts" / "markitdown" / "HWGzQlrJOqM.md").exists()


def test_approach_a_processes_local_srt_with_devanagari_and_timestamps(tmp_path: Path) -> None:
    vid_dir = tmp_path / "input" / "licensed_captions" / "6yCFruBXyMw"
    vid_dir.mkdir(parents=True)
    (vid_dir / "6yCFruBXyMw.hi.manual.srt").write_text(
        "1\n00:00:02,000 --> 00:00:05,000\nआज हम Kedarnath यात्रा पर हैं।\n",
        encoding="utf-8",
    )
    videos = [
        {
            "video_id": "6yCFruBXyMw",
            "canonical_url": "https://www.youtube.com/watch?v=6yCFruBXyMw",
            "title": "Kedarnath",
            "declared_audio_language": "hi",
        }
    ]
    res = run_approach_a_markitdown_local(videos, tmp_path)
    assert res[0]["status"] == "success"
    assert res[0]["timestamps_preserved"] is True
    assert "यात्रा" in (tmp_path / "transcripts" / "markitdown" / "6yCFruBXyMw.md").read_text(encoding="utf-8")


def test_approach_b_blocks_honestly_without_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    videos = [
        {
            "video_id": "0WOAd9cdAUA",
            "canonical_url": "https://www.youtube.com/watch?v=0WOAd9cdAUA",
            "title": "Varanasi",
            "declared_audio_language": "en",
        }
    ]
    results, failures = run_approach_b_gemini(videos, tmp_path)
    assert len(results) == 1
    assert len(failures) == 1
    assert failures[0]["status"] == "blocked_missing_api_key"
    assert failures[0]["model"] == "gemini-helium"
    assert failures[0]["api_surface"] == "interactions.create"
    assert not (tmp_path / "transcripts" / "gemini" / "0WOAd9cdAUA_transcript.md").exists()
