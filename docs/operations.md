# Operations Runbook — Tripzy YouTube Travel RAG

> All commands assume working directory `E:\Projects\tripzy\youtube-rag-poc` and use the isolated `.venv` interpreter. Never print, log, or package `.env` or secret values.

## 1. Environment Configuration (Secret-Free Settings)

Authoritative defaults live in `src/config.py`. Optional runtime overrides via environment variables:

| Variable | Default | Description |
|---|---|---|
| `TRIPZY_RAG_ENV` | `local` | `local \| dev \| staging \| prod` |
| `LOG_LEVEL` | `INFO` | `DEBUG \| INFO \| WARNING \| ERROR \| CRITICAL` |
| `GEMINI_MODEL` | `gemini-helium` | Video-understanding model (separate path) |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model (changing triggers compatibility guard!) |
| `GEMINI_EMBEDDING_DIM` | `768` | Output dimensionality (`1..3072`) |
| `GEMINI_RAG_MODEL` | `gemini-3.5-flash-lite` | Answer model (shared by RAG & baseline) |
| `GEMINI_RAG_TEMPERATURE` | `0.1` | Generation temperature |
| `VECTOR_BACKEND` | `sqlite_numpy` | `sqlite_numpy` (default) or `chromadb` (blocked by Windows App Control) |
| `VECTOR_COLLECTION_NAME` | `tripzy_youtube_rag_pilot` | Active collection / SQLite filename stem |
| `VECTOR_DB_DIR` | `<base_dir>/vector_db` | Vector database directory |
| `SQLITE_BUSY_TIMEOUT_MS` | `5000` | SQLite lock wait timeout |
| `CHUNK_MAX_CHARS` | `1600` | Max characters per passage chunk |
| `CHUNK_OVERLAP_CHARS` | `200` | Overlap between split chunks |
| `RETRIEVAL_TOP_K` | `6` | Default top-k chunks retrieved (`1..50`) |
| `RAG_MIN_SIMILARITY` | unset (`None`) | Optional relevance cutoff once calibrated on labelled set |
| `MAX_CONTEXT_CHARS` | `12000` | Context character budget passed to LLM |
| `API_TIMEOUT_SECONDS` | `30.0` | API timeout setting |
| `API_MAX_RETRIES` | `5` | Bounded retry cap |
| `EMBEDDING_PACING_SECONDS` | `0.75` | Sleep between live embedding calls (respects 30k TPM Free Tier) |
| `INGESTION_PACING_SECONDS` | `1.0` | Sleep between MarkItDown conversion requests |

`GEMINI_API_KEY` is loaded **only** when a live API command actually requires it (`require_gemini_api_key`). Offline commands (`src.health`, `pytest`, `ingest --dry-run`, `benchmark_vector_store.py`) never load `.env`.

## 2. Routine Commands

### Health check (read-only, zero API calls)
```powershell
.\.venv\Scripts\python.exe -m src.health
```
Exit code `0` = healthy, `1` = degraded/error.

### Automated offline test suite (zero API calls)
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

### Dry-run 50-video source inventory (read-only, zero DB writes)
```powershell
.\.venv\Scripts\python.exe -m src.ingest --dry-run
```

### Vector store benchmark (uses backup copy + synthetic data; never alters live DB)
```powershell
.\.venv\Scripts\python.exe scripts\benchmark_vector_store.py
```

### Incremental MarkItDown retry (network; do not bypass YouTube rate limits)
```powershell
.\.venv\Scripts\python.exe -m src.markitdown_ingest --retry-failed --max-retries 1 --sleep 2.0
```
Wait until `next_eligible_retry_at` for `rate_limited` entries.

### Incremental ingestion of newly available sources (uses live embedding API!)
```powershell
.\.venv\Scripts\python.exe -m src.ingest --video-id <VIDEO_ID>
```
**Concurrency guarantee:** `ingest_selected_sources()` acquires a single-host global run lock (`metadata/.ingest_run.lock`, token-owned with guarded stale-lock recovery) across the entire ledger read → chunk → embed → transactional DB replace → atomic ledger save cycle. Two concurrent ingestion runs serialize cleanly and preserve both updates in `metadata/ingestion_ledger.json` and SQLite. `embed_chunks_resumable()` keeps its independent manifest lock (`chunks/.embedding_manifest.json.lock`). Read-only `--dry-run` inventory never acquires the ingestion lock. Distributed multi-host ingestion will require external source-level locking or a task queue (out of scope here).

### Grounded RAG QA (uses live embedding + QA APIs!)
```powershell
.\.venv\Scripts\python.exe -m src.rag_qa --question "What cafes are mentioned in Spiti Valley?" --with-baseline
```

### Safe distribution archive (excludes `.env*`, `.venv`, caches, logs, zips)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\package_poc.ps1
```

## 3. Backup & Restore Procedure

### Creating an online SQLite backup (safe while WAL readers exist)
```powershell
.\.venv\Scripts\python.exe -c "import sqlite3, pathlib; src=sqlite3.connect('file:vector_db/tripzy_youtube_rag_pilot.sqlite?mode=ro', uri=True); dst=sqlite3.connect('backups/manual_backup.sqlite'); src.backup(dst); dst.close(); src.close(); print('ok')"
```
Current verified baseline backup:
`backups/tripzy_youtube_rag_pilot_baseline_20261226.sqlite` (`416` rows, `6,119,424` bytes, `PRAGMA integrity_check == ok`, SHA-256 `70c5dfc890114f57ba7bdbc3be8e7fe2a7cf1bb486cceae72909dd6b7121bf5e`).

### Restoring from backup
1. Stop any running ingestion/QA processes.
2. Verify backup integrity (`PRAGMA integrity_check == ok`) and row count.
3. Preserve the current DB file under `backups/pre_restore_<timestamp>.sqlite` before replacing.
4. Remove stale `-wal` and `-shm` sidecar files if present in `vector_db/`.
5. Copy the verified backup into `vector_db/tripzy_youtube_rag_pilot.sqlite`.
6. Run `.\.venv\Scripts\python.exe -m src.health` to confirm `status == "healthy"`.

## 4. Troubleshooting

- **`VectorStoreCompatibilityError`:** Refuse to force past it. Verify `GEMINI_EMBEDDING_MODEL`, `GEMINI_EMBEDDING_DIM`, and `VECTOR_BACKEND` match the existing collection, or create a new `VECTOR_COLLECTION_NAME` when intentionally changing models/dimensions.
- **`QuotaExhaustedError`:** Daily quota exhausted. Wait for quota reset — do not loop retries.
- **`TimeoutError` on `.lock` file:** Verify no other ingestion/embedding process is running before removing a stale lock file left by an abrupt OS kill.
- **Corrupted `embedding_manifest.json`:** Stop and inspect; `load_manifest()` fails loudly rather than silently overwriting cached embeddings.
