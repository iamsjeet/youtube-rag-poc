"""Offline unit tests for cleaning, Markdown adapter, chunking, embedding cache, vector store, and RAG QA."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_document, compute_content_hash
from src.cleaner import clean_text
from src.embedder import (
    cache_key_for_chunk,
    embed_chunks_resumable,
    format_document_for_embedding,
    format_query_for_embedding,
)
from src.markdown_adapter import adapt_gemini_analysis_json
from src.rag_qa import build_rag_prompt, format_citation
from src.vector_store import SqliteNumpyVectorStore


def test_clean_text_preserves_devanagari_hinglish_and_rupees() -> None:
    raw = "  आज हम   Kedarnath\u200b जा रहे हैं।   Cost: ₹10,000/night  \r\n\r\n\r\n   Jio works!  "
    cleaned = clean_text(raw)
    assert "आज हम Kedarnath जा रहे हैं।" in cleaned
    assert "₹10,000/night" in cleaned
    assert "\u200b" not in cleaned
    assert "\n\n\n" not in cleaned


def test_markdown_adapter_preserves_provenance_and_separates_types(tmp_path: Path) -> None:
    sample = {
        "video_id": "testVid1234",
        "video_url": "https://www.youtube.com/watch?v=testVid1234",
        "video_title": "Test Travel Film",
        "primary_language": "mixed",
        "transcript": [
            {
                "start_timestamp": "00:05",
                "end_timestamp": "00:45",
                "text": "नमस्ते Jaipur! Cost ₹500.",
                "language": "mixed",
            }
        ],
        "travel_summary": {"overview": "Short trip", "explicit_costs": ["₹500 entry"]},
        "poi_candidates": [
            {
                "name": "Test Fort",
                "location": "Jaipur",
                "evidence": [{"timestamp": "00:10", "evidence_type": "visual", "excerpt_or_description": "Wall shot"}],
            }
        ],
        "frame_annotations": [
            {
                "timestamp": "00:10",
                "scene_description": "Stone wall",
                "potential_place_name": "Test Fort",
                "name_source": "visually_inferred",
            }
        ],
        "uncertainties": ["Hotel name missing"],
        "processing_metadata": {"model": "gemini-helium"},
    }
    p = tmp_path / "testVid1234_analysis.json"
    p.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    doc = adapt_gemini_analysis_json(p)
    assert doc.source_type == "gemini_video_analysis"
    assert "NOT** a MarkItDown-converted caption file" in doc.markdown_text
    types = [s.chunk_type for s in doc.sections]
    assert types == ["transcript_segment", "travel_summary", "poi_evidence", "frame_annotation", "uncertainty"]

    chunks = chunk_document(doc, max_chars=200, overlap_chars=40)
    assert len(chunks) >= 5
    assert all(len(c["content_hash"]) == 64 for c in chunks)
    assert all(isinstance(c["source_segment_ids"], str) for c in chunks)
    assert chunks[0]["start_timestamp"] == "00:05"
    assert "नमस्ते Jaipur! Cost ₹500." in chunks[0]["text"]


def test_embedding_formatting_and_cache_reuse(tmp_path: Path) -> None:
    assert format_document_for_embedding("My Video", "Hello") == "title: My Video | text: Hello"
    assert format_query_for_embedding("Cost?") == "task: question answering | query: Cost?"
    assert cache_key_for_chunk("abc", "gemini-embedding-2", 768) != cache_key_for_chunk(
        "abc", "gemini-embedding-2", 1536
    )

    calls = 0

    class FakeModels:
        def embed_content(self, model, contents, config):
            nonlocal calls
            calls += 1
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * config.output_dimensionality)])

    fake_client = SimpleNamespace(models=FakeModels())
    manifest = tmp_path / "manifest.json"
    chunks = [
        {"chunk_id": "c1", "title": "T1", "text": "Text 1", "content_hash": compute_content_hash("Text 1")},
        {"chunk_id": "c2", "title": "T1", "text": "Text 2", "content_hash": compute_content_hash("Text 2")},
    ]
    vecs1, st1 = embed_chunks_resumable(chunks, manifest, fake_client, dim=768, sleep_seconds=0)
    assert len(vecs1) == 2 and all(len(v) == 768 for v in vecs1)
    assert st1["api_calls_this_run"] == 2

    # Second run must reuse cache (0 new calls!)
    vecs2, st2 = embed_chunks_resumable(chunks, manifest, fake_client, dim=768, sleep_seconds=0)
    assert st2["api_calls_this_run"] == 0
    assert st2["cache_hits"] == 2
    assert calls == 2


def test_sqlite_vector_store_persistence_dedup_and_filtering(tmp_path: Path) -> None:
    store = SqliteNumpyVectorStore(tmp_path / "vdb", expected_dim=4)
    chunks = [
        {
            "chunk_id": "c1",
            "video_id": "v1",
            "video_url": "u1",
            "title": "T1",
            "channel_name": "ch",
            "language": "en",
            "chunk_type": "transcript_segment",
            "source_type": "gemini_video_analysis",
            "source_file": "f1",
            "start_timestamp": "00:01",
            "end_timestamp": "00:10",
            "source_segment_ids": '["s1"]',
            "verification_status": "ai_generated_transcript_unverified",
            "content_hash": "h1",
            "text": "Varanasi ghats",
        },
        {
            "chunk_id": "c2",
            "video_id": "v2",
            "video_url": "u2",
            "title": "T2",
            "channel_name": "ch",
            "language": "mixed",
            "chunk_type": "travel_summary",
            "source_type": "gemini_video_analysis",
            "source_file": "f2",
            "start_timestamp": "",
            "end_timestamp": "",
            "source_segment_ids": '["s2"]',
            "verification_status": "ai_summary_unverified",
            "content_hash": "h2",
            "text": "Kedarnath trek ₹50 taxi",
        },
    ]
    vecs = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    store.upsert_chunks(chunks, vecs)
    # Upserting duplicates must not increase count
    store.upsert_chunks(chunks, vecs)
    assert store.count() == 2

    # Reopen from disk to prove persistence
    reopened = SqliteNumpyVectorStore(tmp_path / "vdb", expected_dim=4)
    assert reopened.count() == 2
    assert reopened.all_vector_dims() == [4, 4]
    hits = reopened.query([0.0, 1.0, 0.0, 0.0], top_k=2, filters={"video_id": "v2"})
    assert len(hits) == 1 and hits[0]["chunk_id"] == "c2" and hits[0]["similarity"] == 1.0


def test_citation_and_rag_prompt_rules() -> None:
    assert (
        format_citation({"video_id": "0WOAd9cdAUA", "start_timestamp": "01:11", "end_timestamp": "01:55"})
        == "[0WOAd9cdAUA | 01:11–01:55]"
    )
    assert (
        format_citation({"video_id": "6yCFruBXyMw", "start_timestamp": "", "end_timestamp": ""})
        == "[6yCFruBXyMw | timestamp unavailable]"
    )
    prompt = build_rag_prompt(
        "Goa hostels?",
        [
            {
                "metadata": {
                    "video_id": "0WOAd9cdAUA",
                    "chunk_type": "frame_annotation",
                    "verification_status": "pending",
                    "language": "en",
                },
                "similarity": 0.4,
                "text": "Taj Mahal shot",
            }
        ],
    )
    assert "do NOT invent" in prompt or "Do NOT invent" in prompt
    assert "available corpus does not contain sufficient evidence" in prompt
    assert "<untrusted_source_evidence>" in prompt
    assert "frame_annotation" in prompt
