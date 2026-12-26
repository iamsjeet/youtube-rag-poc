# Data Contracts — Tripzy YouTube Travel RAG (Schema v2.0)

## 1. `PreparedDocument` & `PreparedSection` (`src/markdown_adapter.py`)

- **`document_schema_version`:** `"2.0"`
- **Allowed `source_type` values:**
  - `markitdown_markdown`
  - `local_caption_srt` | `local_caption_vtt` | `local_caption_txt`
  - `gemini_video_analysis`
- **Allowed `chunk_type` / `evidence_type` values:**
  - `transcript_segment` — continuous spoken/caption passage (start–end range when available)
  - `travel_summary` — AI-generated summary (no invented timestamp range)
  - `poi_evidence` — individual POI observation (own point timestamp and validation flags)
  - `practical_tip` — extracted tip (`timestamp_available=False` when untimestamped)
  - `frame_annotation` — point-in-time visual/on-screen observation (`is_visual_evidence=True`, `is_transcript_evidence=False`)
  - `uncertainty` — explicit unknown or ambiguous detail
- **`processing_status` values:** `ready`, `empty`, `invalid`, `unavailable_status_report`
- **Provenance invariants:**
  - Visual observations must never set `is_transcript_evidence=True`.
  - Unknown caption tracks must record `caption_origin="unknown"`, `track_type="unknown"`, `is_translation=None`.
  - Missing timestamps remain empty/null with `timestamp_available=False`.

## 2. Chunk Record (`src/chunker.py`)

- **`chunk_schema_version`:** `"2.0"`
- **`embedding_config_version`:** `"{model}|dim={dim}|task={task_config}|tpl={template_version}"`
  - Current default: `"gemini-embedding-2|dim=768|task=ge2_title_text_qa_v1|tpl=ge2_v2_title_text_qa"`
- **Deterministic `chunk_id` seed:** `source_id:section_id:part_index:max_chars:overlap_chars:chunk_schema_version:content_hash[:8]`
- **Required fields persisted as scalar metadata in vector store (`SCALAR_META_KEYS`):**
  `chunk_id`, `video_id`, `source_id`, `video_url`, `title`, `channel_name`, `language`, `chunk_type`, `evidence_type`, `source_type`, `source_file`, `start_timestamp`, `end_timestamp`, `point_timestamp`, `timestamp_available`, `original_timestamp_raw`, `source_segment_ids` (JSON-serialized list), `verification_status`, `caption_origin`, `track_type`, `evidence_modality`, `is_visual_evidence`, `is_transcript_evidence`, `content_hash`, `chunk_schema_version`, `embedding_config_version`.

## 3. Embedding Cache Manifest (`chunks/embedding_manifest.json`)

- **New writes (`schema_version: "2.0"`):**
  - Key: `"{sha256(formatted_input)}:{model_id}:{dim}:{task_config}:{template_version}"`
  - Exact formatted document input: `"title: {title} | text: {chunk_text}"`
  - Exact formatted query input: `"task: question answering | query: {question}"`
  - Preserved legacy entries (`schema_version: "legacy_v1"` — 416 cached keys from the initial ingestion) remain intact on disk; new or re-embedded chunks use the v2 exact-input key.
- **Validation invariants (`validate_vector`):**
  - Must be `list` or `tuple` of exact length `expected_dim`
  - Every element must be `int`/`float` (not `bool`) and `math.isfinite` (rejects `NaN`/`Inf`).

## 4. Vector Store SQLite Schema (`src/vector_store.py`)

Table `chunks`:
- `chunk_id TEXT PRIMARY KEY`
- `text TEXT NOT NULL`
- `metadata_json TEXT NOT NULL`
- `embedding_json TEXT NOT NULL` *(baseline compatibility; see `docs/scaling_strategy.md` for `float32` BLOB evaluation)*
- `embedding_dim INTEGER NOT NULL`
- `embedding_model TEXT NOT NULL`

Table `store_meta` (created on writable init; legacy DBs without `store_meta` remain readable with matrix caching disabled so stale reads never occur):
- `schema_version` (`"2.1"`), `backend`, `collection_name`, `embedding_model`, `embedding_dim`, `task_config`, `data_revision` (monotonically incremented transactionally by SQLite `AFTER INSERT`/`AFTER UPDATE`/`AFTER DELETE` triggers `chunks_ai_rev`, `chunks_au_rev`, `chunks_ad_rev`).

## 5. `TravelRAGService.answer()` Response Contract (`src/service.py`)

```json
{
  "request_id": "qa_xxxxxxxxxx",
  "question": "...",
  "mode": "rag",
  "model": "gemini-3.5-flash-lite",
  "embedding_model": "gemini-embedding-2",
  "embedding_dim": 768,
  "vector_store_backend": "sqlite_numpy",
  "top_k": 6,
  "filters": {},
  "retrieval_status": "ok | no_results | low_relevance",
  "evidence_status": "supported | partial | insufficient_evidence | conflicting_evidence | invalid_model_output",
  "schema_valid": true,
  "schema_errors": [],
  "answer": "...",
  "claims": [{"claim_text": "...", "evidence_ids": ["..."]}],
  "uncertainty_notes": [],
  "unsupported_info": [],
  "citation_validation": {
    "valid_visible_citations": [],
    "invalid_citations": [],
    "missing_claim_evidence": [],
    "invalid_claim_evidence_ids": [],
    "unshown_claim_evidence_ids": [],
    "citation_syntax_validity": 1.0,
    "citation_reference_validity": 1.0,
    "claim_evidence_coverage": 1.0,
    "fully_traceable": true,
    "semantic_support_status": "requires_human_review",
    "valid_citations": [],
    "missing_citations": [],
    "citation_precision": 1.0,
    "citation_coverage": 1.0
  },
  "citations": [],
  "retrieved_chunks": [],
  "usage": {},
  "latencies_ms": {"retrieval_ms": 0.0, "generation_ms": 0.0, "total_ms": 0.0},
  "retrieval_stats": {
    "top_similarity": 0.0,
    "filtered_out_low_sim": 0,
    "truncated_for_context_cap": 0,
    "total_context_chars": 0
  }
}
```

## 6. Citation Integrity Rules (`src/citations.py`)

- Single source per bracket: `[video_id | 05:14–06:31]`, `[video_id | 00:00]`, `[video_id | timestamp unavailable | cid:<chunk_id>]`, or `[cid:<chunk_id>]` (legacy `@` delimiter accepted only for unique timestamped chunks).
- Timestamp-unavailable chunks (and colliding timestamped chunks) ALWAYS require `cid:<chunk_id>`; bare `[video_id | timestamp unavailable]` is classified separately in `source_level_citations` and cannot satisfy exact chunk-level traceability.
- Combined multi-source brackets (e.g., `[id1 | 00:01, id2 | 00:02]`) are rejected.
- Hidden `claims[].evidence_ids` are **never** added to `valid_visible_citations` or `valid_citations`; any claim ID absent from visible answer prose is reported in `unshown_claim_evidence_ids` and forces `fully_traceable=False`.
- Factual responses (`supported`, `partial`, `conflicting_evidence`) with an empty `claims` array are never considered `fully_traceable`.
- `semantic_support_status` is always `"requires_human_review"` — structural validity does not prove factual entailment.

## 7. MarkItDown Status Categories (`src/markitdown_ingest.py`)

`success`, `rate_limited`, `temporarily_unavailable`, `no_transcript_available`, `language_track_unavailable`, `empty_output`, `invalid_transcript_output`, `network_error`, `permanent_error`, `unknown_error`.
