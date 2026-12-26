# Scaling Strategy — Tripzy YouTube Travel RAG

## 1. Empirical Vector Store Benchmarks (`reports/vector_store_benchmark.json`)

Measured locally on Python 3.14.7 / NumPy (`dim=768`, `top_k=6`, `25` queries for warm cache & BLOB; `25` queries for JSON scan at `416`/`5k`, `5` at `10k`). Live `vector_db/tripzy_youtube_rag_pilot.sqlite` was **not modified**; real-corpus numbers used a temporary copy of the verified backup.

| Corpus | Vectors | JSON DB (MB) | BLOB DB (MB) | RAM Matrix (MB) | JSON Full-Scan p50 / p95 (ms) | Cached NumPy Warm p50 / p95 (ms) | Cold Load + 1st Query (ms) | `float32` BLOB Scan p50 / p95 (ms) | Top-6 Rank Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `real_backup_416` | 416 | 5.84 | 1.66 | 1.22 | 189.66 / 217.16 | **3.96 / 4.56** | 182.54 | 12.41 / 14.91 | 25/25 (cached & BLOB) |
| `synthetic_5000` | 5,000 | 78.28 | 19.68 | 14.65 | 4,172.54 / 4,358.26 | **6.64 / 21.35** | 4,194.87 | 135.76 / 148.72 | 25/25 (cached & BLOB) |
| `synthetic_10000` | 10,000 | 156.54 | 39.36 | 29.30 | 2,279.08 / 8,006.69 | **2.44 / 4.64** | 2,286.93 | 71.06 / 87.92 | 5/5 (cached & BLOB) |

> *Measurement note:* Warm query latency (~2.4–6.6 ms p50) includes a lightweight read-only SQLite `PRAGMA data_version` + `COUNT(*)` check on each query so cross-connection writes automatically invalidate the cached matrix. Cold-load timing variance between 5,000 and 10,000 synthetic runs reflects local host CPU scheduling during the benchmark.

## 2. Key Findings

1. **In-memory row-normalized `float32` matrix cache** yields **~48× speedup** at 416 vectors and **~600–900× speedup** at 5,000–10,000 vectors with **100% exact top-6 rank agreement** vs. the legacy JSON full-scan.
2. **Storage migration decision for current 416-vector DB:** **No migration performed.** Converting `embedding_json` to `float32` BLOB shrinks DB size from `5.84 MB` to `1.66 MB` (`3.5×`), and preserves exact top-6 rankings (`25/25`), but is unnecessary risk for 416 vectors when warm queries already finish in `~4 ms` p50 and cold load is `183 ms`.
3. **Cold-start bottleneck:** Beyond ~2,000 vectors, JSON parsing dominates cold load (`2–4 s` at 5k–10k). Switching the SQLite column to `float32` BLOB removes JSON parsing overhead and cuts disk footprint ~4×.
4. **Hard limits of SQLite + NumPy (do NOT claim unlimited scalability):**
   - Single-writer serialization (even with WAL mode).
   - Every process loads its own in-memory copy of the `(N, D)` `float32` matrix (`~29.3 MB` per 10k vectors × 768 dims).
   - Exact brute-force scan scales linearly `O(N × D)`; no HNSW/IVF approximate index.
   - No distributed sharding, replication, or server-side metadata indexing for millions of chunks.

## 3. Staged Migration Thresholds

| Stage / Corpus Scale | Recommended Backend | Trigger Criteria | Migration Approach |
|---|---|---|---|
| **Current POC (≤2,000 vectors, single host)** | `SqliteNumpyVectorStore` (JSON + matrix cache) | Active today (416 vectors, ~4 ms warm p50) | Keep unchanged; backup verified |
| **Growth POC (2,000–50,000 vectors, single writer)** | SQLite + `float32` BLOB + matrix cache | Cold load >1 s or DB >50 MB | Dual-read/backfill script verified on backup copy before cutover |
| **Production / Multi-writer (>50,000 vectors or concurrent API workers)** | **Qdrant** or **PostgreSQL + `pgvector` (HNSW)** | Multi-service writes, HA, RBAC, hybrid BM25+vector, or horizontal autoscaling | Implement new `VectorStore` subclass behind existing ABC; keep `embedding_config_version` identical or re-embed cleanly into a versioned collection |

## 4. Embedding & Cost Considerations

- **Gemini Embedding 2 Free Tier** rate limit observed earlier: `30,000` tokens/min (`HTTP 429`). Sequential pacing (`0.75 s`) and exact-input SHA-256 caching avoid duplicate calls.
- **Re-embedding trigger:** Because `cache_key_for_formatted_input()` hashes `title + text + model + dim + task_config + template_version`, changing any of those cleanly invalidates only affected entries. When upgrading models or dimensions in production, build a **new versioned collection** (e.g., `tripzy_youtube_rag_v3_dim1536`), benchmark against `evaluations/benchmark_v2_schema.json`, and cut over atomically.
- **Corpus ingestion bottleneck:** YouTube caption access (not vector search) is the primary bottleneck — 25 of 50 MarkItDown URLs failed due to YouTube IP/rate limits or track mismatch. Scaling ingestion legally requires creator-provided/licensed captions or authorized official API access rather than proxy rotation or access bypasses.
