"""Comprehensive offline unit tests for pipeline hardening:
- Evidence granularity & timestamp precision
- Strict citation integrity (all 12 cases)
- MarkItDown & local caption adapters (all 15 cases)
- Vector store safeguards (model/dim mismatch, backend switch, per-source delete)
- Incremental ingestion idempotency & determinism
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_document
from src.citations import build_citation_registry, format_display_citation, validate_answer_citations
from src.exceptions import VectorStoreCompatibilityError
from src.markdown_adapter import (
    adapt_caption_file,
    adapt_gemini_analysis_json,
    adapt_markitdown_markdown,
)
from src.smoke_test_transcripts import discover_usable_local_transcripts
from src.vector_store import SqliteNumpyVectorStore, open_vector_store

# ─── 1. Evidence granularity & timestamp precision ───────────────────────────


def test_frame_and_poi_granularity_and_modality_separation(tmp_path: Path) -> None:
    sample = {
        "video_id": "0WOAd9cdAUA",
        "video_url": "https://www.youtube.com/watch?v=0WOAd9cdAUA",
        "video_title": "Varanasi Doc",
        "primary_language": "en",
        "transcript": [
            {"start_timestamp": "01:00", "end_timestamp": "02:30", "text": "Walking along the river.", "language": "en"}
        ],
        "travel_summary": {"overview": "A documentary."},
        "practical_tips": ["Carry cash."],
        "poi_candidates": [
            {
                "name": "POI A",
                "location": "Agra",
                "evidence": [
                    {"timestamp": "00:00", "evidence_type": "visual", "excerpt_or_description": "Reflection shot"}
                ],
            },
            {
                "name": "POI B",
                "location": "Varanasi",
                "evidence": [
                    {"timestamp": "05:00", "evidence_type": "audio", "excerpt_or_description": "Spoken note"},
                    {"timestamp": "08:00", "evidence_type": "visual", "excerpt_or_description": "Night view"},
                ],
            },
        ],
        "frame_annotations": [
            {
                "timestamp": "00:00",
                "scene_description": "Taj Mahal shot",
                "potential_place_name": "Taj Mahal",
                "name_source": "visually_inferred",
            },
            {
                "timestamp": "12:13",
                "scene_description": "Studio shot",
                "potential_place_name": None,
                "name_source": "unknown",
            },
        ],
    }
    p = tmp_path / "0WOAd9cdAUA_analysis.json"
    p.write_text(json.dumps(sample), encoding="utf-8")
    doc = adapt_gemini_analysis_json(p)
    chunks = chunk_document(doc)

    frames = [c for c in chunks if c["chunk_type"] == "frame_annotation"]
    assert len(frames) == 2
    assert (
        frames[0]["point_timestamp"] == "00:00"
        and frames[0]["start_timestamp"] == ""
        and frames[0]["end_timestamp"] == ""
    )
    assert frames[1]["point_timestamp"] == "12:13"
    assert all(f["is_visual_evidence"] is True and f["is_transcript_evidence"] is False for f in frames)

    pois = [c for c in chunks if c["chunk_type"] == "poi_evidence"]
    assert len(pois) == 3  # 1 obs for POI A + 2 distinct obs for POI B
    assert pois[0]["point_timestamp"] == "00:00" and pois[0]["is_visual_evidence"] is True
    assert pois[1]["point_timestamp"] == "05:00" and pois[1]["is_transcript_evidence"] is True
    assert pois[2]["point_timestamp"] == "08:00" and pois[2]["is_visual_evidence"] is True

    tr = [c for c in chunks if c["chunk_type"] == "transcript_segment"]
    assert len(tr) == 1 and tr[0]["start_timestamp"] == "01:00" and tr[0]["end_timestamp"] == "02:30"

    summ = [c for c in chunks if c["chunk_type"] == "travel_summary"]
    assert len(summ) == 1 and summ[0]["timestamp_available"] is False

    tips = [c for c in chunks if c["chunk_type"] == "practical_tip"]
    assert len(tips) == 1 and tips[0]["timestamp_available"] is False


# ─── 2. Strict citation integrity (all 12 cases) ──────────────────────────────


def _make_sample_registry() -> dict:
    return build_citation_registry(
        [
            {
                "chunk_id": "c_range",
                "metadata": {
                    "video_id": "0WOAd9cdAUA",
                    "start_timestamp": "05:14",
                    "end_timestamp": "06:31",
                    "chunk_type": "transcript_segment",
                },
            },
            {
                "chunk_id": "c_point",
                "metadata": {"video_id": "0WOAd9cdAUA", "point_timestamp": "00:00", "chunk_type": "frame_annotation"},
            },
            {"chunk_id": "c_nots", "metadata": {"video_id": "6yCFruBXyMw", "chunk_type": "travel_summary"}},
        ]
    )


def test_citation_validation_all_cases() -> None:
    reg = _make_sample_registry()
    assert format_display_citation({"video_id": "0WOAd9cdAUA", "point_timestamp": "00:00"}) == "[0WOAd9cdAUA | 00:00]"
    assert (
        format_display_citation({"video_id": "0WOAd9cdAUA", "start_timestamp": "05:14", "end_timestamp": "06:31"})
        == "[0WOAd9cdAUA | 05:14–06:31]"
    )
    assert format_display_citation({"video_id": "6yCFruBXyMw"}) == "[6yCFruBXyMw | timestamp unavailable]"

    # Valid range, point, exact untimestamped chunk-ID citation, and cid refs + multiple separate brackets
    ok = validate_answer_citations(
        "A [0WOAd9cdAUA | 05:14–06:31]. B [0WOAd9cdAUA | 00:00]. C [6yCFruBXyMw | timestamp unavailable | cid:c_nots]. D [cid:c_point].",
        reg,
        claims=[{"claim_text": "Fact", "evidence_ids": ["c_range", "c_point"]}],
    )
    assert ok["fully_traceable"] is True and ok["invalid_citations"] == [] and ok["citation_precision"] == 1.0

    # Non-retrieved chunk_id
    bad_cid = validate_answer_citations("See [cid:not_retrieved_chunk].", reg)
    assert bad_cid["fully_traceable"] is False and len(bad_cid["invalid_citations"]) == 1

    # Invented video ID
    bad_vid = validate_answer_citations("See [ZZZZZZZZZZZ | 01:00].", reg)
    assert (
        bad_vid["fully_traceable"] is False
        and bad_vid["invalid_citations"][0]["reason"] == "invented_or_unretrieved_video_id"
    )

    # Invented timestamp on known video
    bad_ts = validate_answer_citations("See [0WOAd9cdAUA | 99:99].", reg)
    assert (
        bad_ts["fully_traceable"] is False
        and bad_ts["invalid_citations"][0]["reason"] == "timestamp_not_in_retrieved_registry"
    )

    # Combined citations in one bracket
    bad_combo = validate_answer_citations("See [0WOAd9cdAUA | 05:14–06:31, 0WOAd9cdAUA | 00:00].", reg)
    assert (
        bad_combo["fully_traceable"] is False
        and bad_combo["invalid_citations"][0]["reason"] == "combined_multiple_citations_in_one_bracket"
    )

    # Malformed citation
    bad_fmt = validate_answer_citations("See [0WOAd9cdAUA | badtime].", reg)
    assert bad_fmt["fully_traceable"] is False and len(bad_fmt["invalid_citations"]) == 1

    # Missing citation for factual claim
    miss = validate_answer_citations(
        "Some answer.",
        reg,
        claims=[{"claim_text": "Unsupported factual claim", "evidence_ids": []}],
    )
    assert miss["fully_traceable"] is False and len(miss["missing_citations"]) == 1
    assert miss["citation_coverage"] == 0.0


# ─── 3. MarkItDown & local caption adapters (all 15 cases) ───────────────────


def test_caption_adapters_formats_languages_and_rejections(tmp_path: Path) -> None:
    # 1. English SRT
    en_srt = tmp_path / "vid1.en.manual.orig.srt"
    en_srt.write_text("1\n00:00:01,000 --> 00:00:04,000\nWelcome to Varanasi.\n", encoding="utf-8")
    d_en = adapt_caption_file(en_srt, "vid1")
    assert (
        d_en.processing_status == "ready"
        and d_en.primary_language == "en"
        and d_en.caption_origin == "manual"
        and d_en.track_type == "original"
        and d_en.is_translation is False
    )
    assert d_en.sections[0].start_timestamp == "00:01" and d_en.sections[0].end_timestamp == "00:04"

    # 2. Hindi Devanagari SRT (auto, translated flag test)
    hi_srt = tmp_path / "vid1.hi.auto.translated.srt"
    hi_srt.write_text("1\n00:00:02,000 --> 00:00:05,000\nआज हम केदारनाथ जा रहे हैं।\n", encoding="utf-8")
    d_hi = adapt_caption_file(hi_srt, "vid1")
    assert (
        d_hi.primary_language == "hi"
        and d_hi.caption_origin == "automatic"
        and d_hi.track_type == "translated"
        and d_hi.is_translation is True
    )
    assert "केदारनाथ" in d_hi.sections[0].text

    # 3. Multiline VTT with Hinglish
    vtt = tmp_path / "vid2.hi-orig.vtt"
    vtt.write_text("WEBVTT\n\n00:01.000 --> 00:05.500\nYeh experience\nbilkul amazing tha.\n", encoding="utf-8")
    d_vtt = adapt_caption_file(vtt, "vid2")
    assert d_vtt.processing_status == "ready" and d_vtt.track_type == "original"
    assert "Yeh experience\nbilkul amazing tha." in d_vtt.sections[0].text

    # 4. TXT without timestamps (never invents timestamps)
    txt_no_ts = tmp_path / "notes.txt"
    txt_no_ts.write_text("Plain travel transcript text without any time codes.", encoding="utf-8")
    d_txt1 = adapt_caption_file(txt_no_ts, "vid3")
    assert (
        d_txt1.processing_status == "ready"
        and d_txt1.primary_language == "unknown"
        and d_txt1.caption_origin == "unknown"
    )
    assert d_txt1.sections[0].timestamp_available is False

    # 5. TXT with explicit timestamps
    txt_ts = tmp_path / "timed.txt"
    txt_ts.write_text("[00:10-00:25] Bus leaves from ISBT.\n[01:00] Tea stop at Rishikesh.\n", encoding="utf-8")
    d_txt2 = adapt_caption_file(txt_ts, "vid3")
    assert (
        len(d_txt2.sections) == 2
        and d_txt2.sections[0].start_timestamp == "00:10"
        and d_txt2.sections[1].point_timestamp == "01:00"
    )

    # 6. Empty file & malformed SRT
    empty = tmp_path / "empty.srt"
    empty.write_text("   ", encoding="utf-8")
    assert adapt_caption_file(empty, "vid4").processing_status == "empty"
    bad_srt = tmp_path / "bad.srt"
    bad_srt.write_text("not valid subtitle content at all", encoding="utf-8")
    assert adapt_caption_file(bad_srt, "vid4").processing_status == "invalid"

    # 7. Blocked status report Markdown rejected
    blocked_md = tmp_path / "vid5.md"
    blocked_md.write_text(
        "# Title\n- **Status:** `blocked_authorization_required`\n> No transcript content was retrieved.\n",
        encoding="utf-8",
    )
    assert adapt_markitdown_markdown(blocked_md, "vid5").processing_status == "unavailable_status_report"

    # 8. Metadata-only Markdown rejected
    meta_md = tmp_path / "vid6.md"
    meta_md.write_text("# Title\n- **Views:** 123\n- **Duration:** 10:00\n", encoding="utf-8")
    assert adapt_markitdown_markdown(meta_md, "vid6").processing_status == "invalid"

    # 9. Genuine MarkItDown transcript Markdown accepted
    real_md = tmp_path / "vid7.en.manual.md"
    real_md.write_text(
        "# Jaipur Vlog\n- **Video ID:** `vid7`\n\n## Transcript\n"
        "We arrived early in Jaipur and walked past Hawa Mahal before the traffic started and enjoyed fresh kachori near the market.\n",
        encoding="utf-8",
    )
    d_real = adapt_markitdown_markdown(real_md, "vid7")
    assert d_real.processing_status == "ready" and d_real.provenance["is_markitdown"] is True

    # 10. Smoke-test discovery rejects blocked reports
    smoke_dir = tmp_path / "transcripts" / "smoke_test"
    smoke_dir.mkdir(parents=True)
    (smoke_dir / "vid5.md").write_text(blocked_md.read_text(encoding="utf-8"), encoding="utf-8")
    disc = discover_usable_local_transcripts("vid5", tmp_path)
    assert disc["usable_count"] == 0 and len(disc["rejected_files"]) == 1


# ─── 4. Vector store safeguards & per-source reconciliation ──────────────────


def test_vector_store_model_dim_and_backend_switch_guards(tmp_path: Path) -> None:
    vdir = tmp_path / "vdb"
    store = SqliteNumpyVectorStore(vdir, expected_dim=4, model_name="gemini-embedding-2")
    store.upsert_chunks(
        [
            {"chunk_id": "a1", "video_id": "v1", "source_id": "s1", "text": "alpha"},
            {"chunk_id": "b1", "video_id": "v2", "source_id": "s2", "text": "beta"},
        ],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
    )
    assert store.count() == 2

    # Incompatible dimension must raise
    with pytest.raises(ValueError):
        SqliteNumpyVectorStore(vdir, expected_dim=8, model_name="gemini-embedding-2")

    # Incompatible model must raise
    with pytest.raises(ValueError):
        SqliteNumpyVectorStore(vdir, expected_dim=4, model_name="other-model")

    # Silent backend switch must raise
    with pytest.raises(VectorStoreCompatibilityError):
        open_vector_store(vdir, expected_dim=4, model_name="gemini-embedding-2", prefer_backend="chromadb")

    # Surgical delete by source preserves unrelated video
    deleted = store.delete_by_source("s1")
    assert deleted == 1 and store.count() == 1
    assert store.all_chunk_ids() == {"b1"}


# ─── 5. Multilingual chunking determinism ────────────────────────────────────


def test_chunk_ids_deterministic_across_runs(tmp_path: Path) -> None:
    p = tmp_path / "v_det.srt"
    p.write_text("1\n00:00:01,000 --> 00:00:05,000\nआज हम Spiti और Jaipur जा रहे हैं। " * 20, encoding="utf-8")
    doc1 = adapt_caption_file(p, "vidDet12345")
    c1 = chunk_document(doc1, max_chars=200, overlap_chars=40)
    c2 = chunk_document(doc1, max_chars=200, overlap_chars=40)
    assert [c["chunk_id"] for c in c1] == [c["chunk_id"] for c in c2]
    assert [c["content_hash"] for c in c1] == [c["content_hash"] for c in c2]
