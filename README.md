# Tripzy YouTube Travel RAG

Hardened, modular, offline-testable backend foundation for Tripzy's YouTube Travel RAG pipeline.

> **Data & security notice:** This repository contains **source code, tests, documentation, CI/security configuration, and example templates only**. Local YouTube video inventories, transcripts, generated chunks, embeddings, SQLite databases, backups, reports, and `.env` credentials are intentionally excluded by `.gitignore` and must be supplied locally. See [SECURITY.md](SECURITY.md) and [docs/security.md](docs/security.md).

## Architecture

See [docs/architecture.md](docs/architecture.md), [docs/data_contracts.md](docs/data_contracts.md), [docs/operations.md](docs/operations.md), [docs/scaling_strategy.md](docs/scaling_strategy.md), and [docs/development.md](docs/development.md).

```text
Local video manifest (metadata/videos.csv — user-supplied; see metadata/videos.example.csv)
  ├── Source Path A: MarkItDown batch (src/markitdown_ingest.py) & local captions (.srt/.vtt/.txt)
  └── Source Path B: Separate Gemini video-analysis JSON (optional)
          ↓
src/markdown_adapter.py (PreparedDocument v2.0, provenance preserved)
          ↓
src/cleaner.py + src/evidence_validator.py
          ↓
src/chunker.py (schema v2.0, deterministic config-sensitive chunk IDs)
          ↓
src/embedder.py (gemini-embedding-2, 768 dims, exact-input SHA-256 cache)
          ↓
src/vector_store.py (SqliteNumpyVectorStore: WAL, revision triggers, atomic replace, matrix cache)
          ↓
src/retriever.py → src/service.py (TravelRAGService) → src/citations.py (strict inline vs claim checks)
          ↓
src/rag_qa.py (CLI wrapper)  |  src/eval_metrics.py  |  src/health.py
```

## Quick Start

Requires Python `>=3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install locked dependencies (including dev tools: pytest, ruff, pip-audit)
uv sync --locked --group dev

# 2. Run offline tests (no API key, transcripts, or database required)
uv run pytest tests -v

# 3. Lint, format check, lockfile check, and dependency audit
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv lock --check
uv run python -m pip_audit
```

### Optional Live Commands (Require Local Data & `GEMINI_API_KEY`)

```bash
# Copy configuration and example metadata templates locally
cp .env.example .env
cp metadata/videos.example.csv metadata/videos.csv

# Populate GEMINI_API_KEY inside your local .env (never commit or share it)
# Read-only system health check (never reads .env)
uv run python -m src.health

# Dry-run inventory of your local metadata/videos.csv
uv run python -m src.ingest --dry-run

# Grounded RAG QA (live Gemini API calls)
uv run python -m src.rag_qa --question "What cafes are mentioned in Spiti Valley?" --with-baseline
```

### Clean Source Distribution (PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package_poc.ps1
```

## Key Modules

- **Core backend:** `src/config.py`, `src/exceptions.py`, `src/logging_utils.py`, `src/io_utils.py`
- **Ingestion & prep:** `src/markitdown_ingest.py`, `src/ingest.py`, `src/markdown_adapter.py`, `src/cleaner.py`, `src/chunker.py`, `src/evidence_validator.py`
- **Embedding & storage:** `src/embedder.py`, `src/vector_store.py`
- **Retrieval, QA & citations:** `src/retriever.py`, `src/service.py`, `src/rag_qa.py`, `src/citations.py`
- **Evaluation & ops:** `src/eval_metrics.py`, `evaluations/benchmark_v2_schema.json`, `src/health.py`, `scripts/benchmark_vector_store.py`
- **Experiment utilities:** `src/metadata_enrichment.py`, `src/smoke_test_transcripts.py`, `src/five_video_experiment.py`, `src/stable_runner.py`, `src/evaluate_rag.py`, `src/evaluate_rag_v2.py`, `src/final_comparison.py`, `src/coverage_report.py`

## Limitations & Status

- This codebase is a **hardened local backend foundation**, not a deployed production service.
- MarkItDown's `YouTubeConverter` (`0.1.10`) omits per-segment timestamps and selected track IDs; untimestamped chunks require exact `cid:<chunk_id>` citations.
- Windows Application Control may block ChromaDB's `rpds` DLL on some Windows hosts; `sqlite_numpy` is the default backend.
- Structural citation validation checks exact references against retrieved chunks and never proves factual entailment (`semantic_support_status="requires_human_review"`).
- OS advisory locks and SQLite WAL target single-host local storage; multi-host production deployments require Qdrant or PostgreSQL+`pgvector` plus external job coordination.
