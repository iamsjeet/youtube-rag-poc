# Architecture — Tripzy YouTube Travel RAG Foundation

## 1. End-to-End Logical Pipeline

```text
                        INPUT SOURCES
       (metadata/videos.csv — 50 YouTube URLs; local SRT/VTT/TXT;
                existing Gemini video-analysis JSON)
                              |
                              v
                  SOURCE INGESTION & TRACKING
        src/markitdown_ingest.py   (MarkItDown batch + retry + lock)
        src/smoke_test_transcripts.py (authorized local captions)
        src/five_video_experiment.py / stable_runner.py (separate Gemini path)
                              |
                              v
                        TEXT ADAPTERS
        src/markdown_adapter.py -> PreparedDocument (schema v2.0)
        (preserves exact provenance: markitdown_markdown vs gemini_video_analysis
         vs local_caption_{srt,vtt,txt})
                              |
                              v
                    CLEANING & VALIDATION
        src/cleaner.py (conservative Unicode/whitespace normalization)
        src/evidence_validator.py (checks spoken claims vs transcript text)
                              |
                              v
                     DETERMINISTIC CHUNKING
        src/chunker.py (schema v2.0; Devanagari/Hinglish/rupee safe;
        config-sensitive deterministic chunk IDs; fine-grained timestamps)
                              |
                              v
                       EMBEDDING SERVICE
        src/embedder.py (Gemini Embedding 2, 768 dims; exact-input SHA-256
        cache key; finiteness/type/dim validation; error-specific retry)
                              |
                              v
                         VECTOR STORE
        src/vector_store.py (VectorStore ABC; SqliteNumpyVectorStore default
        with WAL mode, busy_timeout, integrity_check, atomic per-source
        replacement, row-normalized float32 NumPy matrix cache; optional Chroma)
                              |
                              v
                       RETRIEVAL SERVICE
        src/retriever.py (deduplication, metadata filters, optional
        calibrated min_similarity gate, max_context_chars cap)
                              |
                              v
                        RAG QA SERVICE
        src/service.py (TravelRAGService — callable backend API, no CLI
        subprocess needed; <untrusted_source_evidence> prompt-injection defense;
        strict JSON schema validation; dynamic corpus refusal)
        src/rag_qa.py (thin CLI wrapper preserving historical flags)
                              |
                              v
                   CITATION & EVIDENCE CHECK
        src/citations.py (separates syntax validity, visible inline reference
        validity, claim-evidence coverage, unshown claim IDs, and human-review
        semantic support status)
                              |
                              v
                STRUCTURED RESPONSE & EVALUATION
        src/eval_metrics.py + evaluations/benchmark_v2_schema.json
        src/health.py (read-only system health CLI)
```

## 2. Responsibility Matrix

| Layer | Module(s) | Responsibility | Key Failure Mode Guarded |
|---|---|---|---|
| Config & Cross-cutting | `src/config.py`, `src/exceptions.py`, `src/logging_utils.py`, `src/io_utils.py` | Single validated config, domain exceptions, secret-redacting logs, atomic IO & file locking | Invalid params, leaked keys in logs, partial JSON writes, concurrent runs |
| Ingestion | `src/markitdown_ingest.py`, `src/ingest.py` | Source fetching, error classification, transactional per-source orchestration | HTML/metadata false successes, silent skips, half-replaced video chunks |
| Adapters & Cleaning | `src/markdown_adapter.py`, `src/cleaner.py`, `src/evidence_validator.py` | Common `PreparedDocument` schema, conservative cleaning, provenance tagging | Visual evidence disguised as spoken speech, lost Devanagari/timestamps |
| Chunking | `src/chunker.py` | Deterministic overlapping passage chunks & point-in-time evidence chunks | Stale chunk IDs after config change, merged unrelated timestamps |
| Embedding | `src/embedder.py` | Independent single-text vectors, exact-input cache identity, vector validation | Stale cache on title/template change, NaN/Inf/bool vectors, wasted daily quota |
| Vector Store | `src/vector_store.py` | Persistent CRUD, atomic per-source replacement, cosine search, matrix cache | Model/dim/task mixing, silent backend switch, lost source data on crash |
| Retrieval & QA | `src/retriever.py`, `src/service.py`, `src/rag_qa.py` | Filtering, relevance gating, context capping, prompt-injection defense, JSON check | Unbounded context, prompt injection, hallucination on empty/low-relevance hits |
| Citation Validation | `src/citations.py` | Strict inline vs claim-level traceability checks | Hidden `claims.evidence_ids` inflating visible citation metrics |
| Evaluation & Ops | `src/eval_metrics.py`, `src/health.py`, `scripts/benchmark_vector_store.py` | IR metrics (`P@k`, `R@k`, `MRR`, `nDCG@k`, OOC rate), readiness checks, scaling benchmarks | Conflating structural validity with factual correctness |

## 3. Source-Path Separation

Two distinct acquisition paths feed `PreparedDocument` without ever being conflated:
1. **`markitdown_markdown` / `local_caption_{srt,vtt,txt}`:** Captions or MarkItDown transcript conversions. Note that `markitdown==0.1.10`'s `YouTubeConverter` drops per-segment timestamps and does not expose the selected track ID; therefore `selected_language` is recorded honestly as `"unknown"` and `timestamps_available` as `False`.
2. **`gemini_video_analysis`:** Previously generated `gemini-helium` Interactions API outputs (`0WOAd9cdAUA`, `6yCFruBXyMw`). Preserved as a separate source type containing timestamped passages, summaries, POI candidates, practical tips, point-in-time frame annotations, and uncertainties.

## 4. Backend Integration Boundary

`TravelRAGService` (`src/service.py`) exposes a dependency-injected Python interface:
- `service.answer(question, top_k=..., filters=..., min_similarity=..., request_id=...)`
- `service.answer_baseline(question, request_id=...)`

Future integration into `tripzy-recommendation-engine` can instantiate `TravelRAGService` directly (swapping `store`, `embed_query_fn`, and `generate_fn` if needed) without modifying CLI flags or spawning subprocesses. No web framework (FastAPI, etc.) is bundled in this POC stage.

## 5. Honest Scope Status

This system is a **hardened, integration-ready local backend foundation**, **not** a deployed production service. Authentication/TLS, centralized secrets management, multi-tenant rate limiting, distributed job queues, monitoring dashboards, CI/CD, and human-audited ground-truth evaluation labels belong to later deployment stages.
