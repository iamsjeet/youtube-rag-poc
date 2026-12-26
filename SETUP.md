# Developer Setup Guide

Complete local setup guide for a new developer working on the **Tripzy YouTube Travel RAG POC** repository.

---

## A. Project Overview

This repository implements an isolated, local backend foundation for Tripzy's YouTube Travel RAG pipeline. It ingests travel video transcripts and structured video analyses, normalizes and chunks evidence with timestamp and modality provenance, embeds chunks with Gemini Embedding 2, persists vectors locally, and serves citation-validated RAG answers via a dependency-injected Python service (`TravelRAGService`) and CLI wrappers.

### High-Level Pipeline

```text
metadata/videos.csv (local manifest)
  ├── MarkItDown transcript fetch (src/markitdown_ingest.py)
  ├── Authorized local captions (.srt, .vtt, .txt)
  └── Separate Gemini video-analysis JSON (optional)
          │
          ▼
src/markdown_adapter.py ──▶ src/cleaner.py ──▶ src/chunker.py
          │
          ▼
src/embedder.py (Gemini Embedding 2, 768 dims) ──▶ src/vector_store.py (sqlite_numpy)
          │
          ▼
src/retriever.py ──▶ src/service.py (TravelRAGService / src/rag_qa.py) ──▶ src/citations.py
```

### Scope & Limitations

- **Foundation status:** This is a **local backend foundation and POC**, **not** a deployed production service. No web API server (FastAPI), frontend UI, distributed task queue, or cloud infrastructure is bundled.
- **No preloaded corpus:** No YouTube URLs, private transcripts, embeddings, or SQLite vector databases are distributed in Git.
- **Capture & attribution constraints:** `markitdown==0.1.10`'s built-in `YouTubeConverter` drops per-segment timestamps and does not expose the selected caption track language (`selected_language="unknown"`, `timestamps_available=False`), so untimestamped chunks cite exact chunk IDs (`[video_id | timestamp unavailable | cid:<chunk_id>]`). YouTube requests may hit IP/rate limits; no proxies, cookies, or access-control bypasses are implemented.
- **Citation checks:** Structural validation verifies exact chunk references against retrieved context; it never establishes semantic entailment or factual truth (`semantic_support_status="requires_human_review"`).

---

## B. Prerequisites

| Requirement | Verified Version / Requirement | Notes |
|---|---|---|
| **Python** | `>=3.11` | Enforced in [pyproject.toml](pyproject.toml); CI tests `3.11` (Windows & Linux) and `3.12` (Linux); verified locally on `3.14`. Download from [python.org](https://www.python.org/downloads/). |
| **uv** | Latest stable | Manages locked virtual environments from `uv.lock`. Install from [Astral uv installation docs](https://docs.astral.sh/uv/getting-started/installation/). |
| **Git** | Standard recent release | Download from [git-scm.com](https://git-scm.com/downloads). |
| **Gemini API Key** | Google AI Studio key | Required **only** for live embedding (`embedder`, `ingest`) and live answer generation (`rag_qa`). **Not** required for offline tests, linting, audit, or `--dry-run`. |
| **Optional: Gitleaks** | `>=8.30` | Recommended for local pre-commit secret scanning (`gitleaks protect --staged --redact`). See [github.com/gitleaks/gitleaks](https://github.com/gitleaks/gitleaks). |

**OS notes:** Locking and tests are verified on both Windows (`msvcrt.locking`) and Linux (`fcntl.flock`). On Windows hosts with strict Application Control policies, script launchers (such as `.venv/Scripts/pip-audit.exe`) and the optional ChromaDB `rpds` DLL may be blocked; invoke `uv run python -m pip_audit` and keep the default `sqlite_numpy` backend.

---

## C. Repository Cloning

Clone the active remote repository and enter the project directory:

```powershell
git clone https://github.com/iamsjeet/youtube-rag-poc.git
cd youtube-rag-poc
git checkout chore/repository-security-hardening  # Switch to active hardening branch if PR is not yet merged into main
```

Create a new feature/documentation branch from the target base before making changes (never commit directly to `main`; see [Section K](#k-development-and-contribution-workflow)).

---

## D. Python Environment and Dependency Installation

Create the isolated `.venv` environment and install exact locked dependencies from `uv.lock`:

```powershell
uv sync --locked --group dev
```

This installs:
- **Runtime packages:** `google-genai`, `markitdown[youtube-transcription]`, `numpy`, `python-dotenv`, and `yt-dlp`.
- **`dev` dependency group:** `pytest` (offline test suite), `ruff` (linting & formatting), and `pip-audit` (vulnerability audit).
- **Default vector backend:** `sqlite_numpy` (SQLite + NumPy with WAL mode, revision triggers, and row-normalized `float32` matrix caching).

### Optional ChromaDB Dependency

`chromadb` is intentionally an **optional** extra (`[project.optional-dependencies] chromadb` in [pyproject.toml](pyproject.toml)) and is **not** installed during normal setup. It is unnecessary for the default `sqlite_numpy` backend, may fail DLL loading under Windows Application Control, and `chromadb==1.5.9` + transitive `orjson==3.13.0` carry unfixed upstream advisories documented in [docs/security.md](docs/security.md#6-dependency-security-findings--remediation). Read that security notice before opting in.

---

## E. Environment Configuration

Use [`.env.example`](.env.example) as the authoritative reference for all supported variables.

### Command Classification

| Mode | Examples | Requires `GEMINI_API_KEY` | Requires Local Corpus / DB |
|---|---|---|---|
| **Offline development** | `pytest`, `ruff`, `uv lock --check`, `pip_audit`, `src.health` | No | No |
| **Local-data workflows** | `src.ingest --dry-run`, `src.metadata_enrichment`, `src.markitdown_ingest` | No | Yes (`videos.csv` / network to YouTube) |
| **Live Gemini workflows** | `src.ingest --video-id ...`, `src.embedder`, `src.rag_qa` | **Yes** | `rag_qa` answers require ingested chunks in `vector_db/` |

### Creating Your Local `.env`

**Windows PowerShell:**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Open `.env` in your local editor and set `GEMINI_API_KEY=` (leave `.env.example` untouched). Never commit `.env` or `.env.txt`, never paste API keys into terminal arguments or chat, and keep secrets out of logs. Already-set process environment variables take precedence over `.env` (`load_dotenv(..., override=False)` via `require_gemini_api_key()` in `src/config.py`).

### Environment Variable Groups (Summary)

| Group | Key Variables in `.env.example` | Purpose |
|---|---|---|
| Runtime & logging | `TRIPZY_RAG_ENV`, `LOG_LEVEL` | Environment tag (`local\|dev\|staging\|prod`) and stdlib log level (`INFO`). |
| Credentials | `GEMINI_API_KEY` | Secret API credential read only by `require_gemini_api_key()`. |
| Models | `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`, `GEMINI_EMBEDDING_DIM`, `GEMINI_RAG_MODEL`, `GEMINI_RAG_TEMPERATURE` | Defaults: `gemini-helium`, `gemini-embedding-2` (`768` dims), `gemini-3.5-flash-lite` (`0.1`). |
| Storage | `VECTOR_BACKEND`, `VECTOR_COLLECTION_NAME`, `VECTOR_DB_DIR`, `SQLITE_BUSY_TIMEOUT_MS` | Defaults to `sqlite_numpy` and `tripzy_youtube_rag_pilot` under `vector_db/`. |
| Chunking & retrieval | `CHUNK_MAX_CHARS`, `CHUNK_OVERLAP_CHARS`, `RETRIEVAL_TOP_K`, `RAG_MIN_SIMILARITY`, `MAX_CONTEXT_CHARS` | Deterministic chunk sizing (`1600`/`200`), retrieval `top_k=6`, context cap `12000`. Leave `RAG_MIN_SIMILARITY` unset until calibrated. |
| API resilience | `API_TIMEOUT_SECONDS`, `API_MAX_RETRIES`, `API_RETRY_BASE_DELAY`, `API_RETRY_MAX_DELAY`, `EMBEDDING_PACING_SECONDS`, `INGESTION_PACING_SECONDS` | HTTP timeout (`30.0s`), bounded retries (`5`), exponential backoff bounds, and rate-limit pacing. |

Verify non-empty key loading without printing the credential:

```powershell
uv run python -c "from pathlib import Path; from src.config import require_gemini_api_key; print('KEY_LOADED:', bool(require_gemini_api_key(Path('.'))))"
```

---

## F. Local Data and Video Manifest Preparation

Real video URLs, transcripts, embeddings, SQLite databases, backups, generated reports, and `.env` secrets are excluded from Git via [`.gitignore`](.gitignore) (default-deny `metadata/*` except `metadata/README.md` and `metadata/videos.example.csv`) so private or copyrighted creator data cannot be published accidentally.

### 1. Create `metadata/videos.csv`

Copy the tracked template [`metadata/videos.example.csv`](metadata/videos.example.csv) to `metadata/videos.csv`:

**Windows PowerShell:**
```powershell
Copy-Item metadata\videos.example.csv metadata\videos.csv
```

**macOS / Linux:**
```bash
cp metadata/videos.example.csv metadata/videos.csv
```

**Expected CSV columns:**

`video_id`, `canonical_url`, `title`, `channel_name`, `declared_audio_language`, `manual_caption_languages`, `auto_caption_languages_count`, `duration_hms`

Replace the placeholder rows (`EXAMPLEDOC1`, `EXAMPLEDOC2`) with real, authorized YouTube video metadata. Alternatively, place one URL per line in a local `input/videos.txt` file and generate `metadata/videos.csv` locally using metadata-only extraction (requires internet access to YouTube):

```powershell
uv run python -m src.metadata_enrichment --input input/videos.txt
```

### 2. Local Source Paths (Provenance Preserved)

The source inventory (`discover_sources_for_all_videos()` in `src/ingest.py` and `discover_usable_local_transcripts()` in `src/smoke_test_transcripts.py`) checks three distinct paths, keeping their `source_type` strictly separate:

1. **Authorized local caption files (`.srt`, `.vtt`, `.txt`):** Place under `input/licensed_captions/<video_id>/` (also checks `transcripts/markitdown/` and `transcripts/smoke_test/` matching `<video_id>*`). Adapted with `source_type="local_caption_{srt,vtt,txt}"`.
2. **MarkItDown YouTube transcripts (`.md`):** Written by `src.markitdown_ingest` into `transcripts/markitdown/<video_id>.md`. Adapted with `source_type="markitdown_markdown"`. Blocked/metadata-only reports are rejected automatically.
3. **Gemini video-analysis JSON (`<video_id>_analysis.json`):** Stored separately under `transcripts/gemini/`. Adapted with `source_type="gemini_video_analysis"`. AI-generated passages, summaries, POI candidates, and frame annotations are never relabeled as MarkItDown captions or verified verbatim ASR.

Never commit files inside `metadata/videos.csv`, `input/`, `transcripts/`, `chunks/`, `vector_db/`, `backups/`, `reports/`, or `.env`.

---

## G. First-Time Verification

Run these **offline** checks immediately after `uv sync --locked --group dev`. None require `GEMINI_API_KEY`, local transcripts, `metadata/videos.csv`, or an existing SQLite database:

```powershell
# 1. Run full offline test suite (uses mocks and isolated temp directories)
uv run pytest tests -v

# 2. Check lint rules across Python sources
uv run ruff check src tests scripts

# 3. Verify formatting consistency
uv run ruff format --check src tests scripts

# 4. Verify pyproject.toml and uv.lock are synchronized
uv lock --check

# 5. Audit installed environment for known dependency vulnerabilities
# (Use `python -m pip_audit` rather than `pip-audit.exe` for Windows compatibility)
uv run python -m pip_audit

# 6. Run read-only configuration and local-state health check (never reads .env)
uv run python -m src.health
```

> **Note on `src.health` before local ingestion:** On a fresh clone with no local database, `src.health` reports `checks.config.status = "healthy"` alongside `overall_status: "degraded"` / `"error"` issues (`vector_store_missing`, `embedding_manifest_missing`, `markitdown_corpus_empty`) until you populate local data. An exit code of `1` from `src.health` on a fresh clone indicates missing local corpus artifacts, not a broken Python environment. Run `uv run pytest tests -v` (`test_live_workspace_preserved_and_health_check_passes` automatically skips when the local DB is absent) to confirm the code passes cleanly without local data.

---

## H. Running the Project

| Command | Purpose | Inputs Required | Network / Gemini API Key | Reads / Writes |
|---|---|---|---|---|
| `uv run python -m src.ingest --dry-run` | Inventory all entries in local manifest and report ingestion eligibility without altering DB | Local `metadata/videos.csv` | No / No | Reads manifest, local sources, `vector_db/` (RO); writes `reports/source_inventory.{json,csv,md}` |
| `uv run python -m src.markitdown_ingest --video-ids <VIDEO_ID>` | Fetch YouTube captions via MarkItDown for specific IDs in `metadata/videos.csv` | Local `metadata/videos.csv` | Yes (YouTube) / No | Writes `transcripts/markitdown/<VIDEO_ID>.md`, `<VIDEO_ID>_metadata.json`, `reports/markitdown_ingestion_status.json` |
| `uv run python -m src.markitdown_ingest --retry-failed --max-retries 1 --sleep 2.0` | Politely retry previously failed entries recorded in `reports/markitdown_ingestion_status.json` | `metadata/videos.csv` + prior `reports/markitdown_ingestion_status.json` | Yes (YouTube) / No | Updates `transcripts/markitdown/` and status JSON; does not trigger retries if no prior failures are recorded |
| `uv run python -m src.ingest --video-id <VIDEO_ID>` | Chunk, embed uncached chunks via Gemini Embedding 2, and atomically upsert one video into SQLite | Local `metadata/videos.csv` + usable source file (`input/`, `transcripts/markitdown/`, or `transcripts/gemini/`) | Yes (Gemini API) / **Yes** (`GEMINI_API_KEY`) | Reads/writes `chunks/embedding_manifest.json`, `vector_db/<collection>.sqlite`, `metadata/ingestion_ledger.json` under `metadata/.ingest_run.lock` |
| `uv run python -m src.rag_qa --question "What cafes are mentioned in Spiti Valley?" --with-baseline` | Embed query, retrieve top-k chunks, generate cited RAG answer + optional corpus-free baseline using identical model/schema | `GEMINI_API_KEY` + ingested chunks in `vector_db/` for corpus answers | Yes (Gemini API) / **Yes** (`GEMINI_API_KEY`) | Reads `vector_db/<collection>.sqlite` (RO); prints answer, citations, retrieved evidence, and baseline comparison |

**Precautions:**
- `src.ingest --dry-run` is **inventory only** — it never embeds or modifies SQLite.
- `src.markitdown_ingest` writes Markdown transcripts only — you must run `src.ingest --video-id <ID>` (or `--all-available`) afterward to chunk, embed, and store vectors in `vector_db/`.
- `src.rag_qa` short-circuits with `Insufficient evidence` for RAG if `vector_db/` is missing/empty (`--with-baseline` still calls the Gemini answer model without corpus context).

---

## I. Project Structure

| Path | Tracked in Git | Purpose |
|---|---|---|
| `src/` | Yes | Core backend modules (`config.py`, `exceptions.py`, `logging_utils.py`, `io_utils.py`, `ingest.py`, `markitdown_ingest.py`, `markdown_adapter.py`, `cleaner.py`, `chunker.py`, `embedder.py`, `vector_store.py`, `retriever.py`, `service.py`, `citations.py`, `rag_qa.py`, `health.py`, `eval_metrics.py`) and experiment scripts. |
| `tests/` | Yes | Offline mocked test suite (`pytest`), including multiprocessing lock, concurrent ingestion, API retry/timeout, schema, citation, and credential-isolation tests. |
| `docs/` | Yes | Architecture, data contracts, operations runbook, scaling benchmarks/thresholds, development guide, and security policy. |
| `scripts/` | Yes | `package_poc.ps1` (fail-closed source ZIP packager) and `benchmark_vector_store.py` (offline SQLite vs NumPy cache vs BLOB benchmark). |
| `metadata/` | Template only | Tracks `README.md` and `videos.example.csv`. Local `videos.csv`, `raw_metadata.json`, `ingestion_ledger.json`, and `.ingest_run.lock` are gitignored. |
| `evaluations/` | Schema only | Tracks `benchmark_v2_schema.json`. Historical local evaluation outputs (`*.json`) are excluded by `.gitignore`. |
| `.github/` | Yes | Cross-platform CI workflow (`ci.yml`) and weekly Dependabot updates (`dependabot.yml` for `uv` and `github-actions`). |
| `chunks/`, `vector_db/`, `transcripts/`, `input/`, `backups/`, `reports/` | **No (runtime only)** | Generated locally during ingestion/execution; strictly excluded by `.gitignore`. |

---

## J. Troubleshooting

| Issue | Likely Cause | Resolution |
|---|---|---|
| Python version rejected by `uv` | Installed Python `< 3.11` | Install Python `3.11+` (`3.11` or `3.12` recommended for CI parity) or run `uv python install 3.11` before `uv sync --locked --group dev`. |
| `ConfigError: Required environment variable GEMINI_API_KEY is missing or empty` | Running `embedder`, `ingest`, or `rag_qa` without key configured | Add `GEMINI_API_KEY` to local `.env` (from `.env.example`) or export it in your shell env. Offline tests and `--dry-run` do not need it. |
| `FileNotFoundError: Local video manifest not found: videos.csv` | Running `ingest` or `markitdown_ingest` before creating local `metadata/videos.csv` | Copy `metadata/videos.example.csv` to `metadata/videos.csv` and populate authorized rows (or run `src.metadata_enrichment`). |
| `Insufficient evidence` on every `rag_qa` query | `vector_db/<collection>.sqlite` does not exist yet or contains no ingested chunks | Ingest usable local sources first via `uv run python -m src.ingest --video-id <VIDEO_ID>` (or check `uv run python -m src.health`). |
| `QuotaExhaustedError` or HTTP `429` during embedding/QA | Free Tier rate (`30k TPM` / RPD) or daily quota exhausted | Daily quota errors fail fast — wait for quota reset instead of retrying in loops; tune `EMBEDDING_PACING_SECONDS` (default `0.75`). |
| `VectorStoreCompatibilityError` | Existing SQLite DB differs in `embedding_model`, `embedding_dim`, `task_config`, or `VECTOR_BACKEND` | Do not force past it; restore matching `.env` settings or configure a new `VECTOR_COLLECTION_NAME` before re-embedding. |
| `TimeoutError` acquiring `.lock` or SQLite busy error | Another ingestion process is active, or an abrupt crash left a lock | Wait for active ingestion to complete. Recovery uses OS advisory guards and dead-PID checks cleanly; inspect stale lock metadata only after confirming no local worker holds it (never delete an active remote-host lock). |
| Windows Application Control blocks `pip-audit.exe` or `chromadb` `rpds` DLL | Host security policy blocks unsigned script launchers or native Python extensions | Run `uv run python -m pip_audit` instead of `pip-audit.exe`, and keep default `VECTOR_BACKEND=sqlite_numpy` instead of installing optional `chromadb`. |

---

## K. Development and Contribution Workflow

Summary of required workflow rules (see [docs/development.md](docs/development.md) for full details):

- Work on short-lived branches created from `main` — **never commit directly to `main`**.
- **Never run `git add .`** — stage only explicitly reviewed files (`git add <file>...`).
- Run `uv run pytest tests -v`, `uv run ruff check src tests scripts`, `uv run ruff format --check src tests scripts`, `uv lock --check`, `uv run python -m pip_audit`, `git diff --check`, and redacted Gitleaks (`gitleaks protect --staged --redact`) before committing.
- Open a pull request against `main` and wait for all CI jobs and human review before merging (never force-push).

---

## L. Documentation and Further Reading

- [README.md](README.md) — Project summary, module map, and quick reference.
- [docs/development.md](docs/development.md) — Quality checks, fail-closed ZIP packaging details, and Git/PR workflow.
- [docs/architecture.md](docs/architecture.md) — End-to-end architecture layers, source provenance separation, and `TravelRAGService` boundary.
- [docs/data_contracts.md](docs/data_contracts.md) — Schemas for `PreparedDocument`, chunks, SQLite `store_meta`, RAG JSON output, and citation rules.
- [docs/operations.md](docs/operations.md) — Configuration table, ingestion locking guarantees, backup/restore procedures, and runbook.
- [docs/scaling_strategy.md](docs/scaling_strategy.md) — Empirical vector-store benchmarks and thresholds for migrating to Qdrant or PostgreSQL + `pgvector`.
- [docs/security.md](docs/security.md) & [SECURITY.md](SECURITY.md) — Key handling, rotation checklist, Gitleaks workflow, CI least privilege, and optional dependency CVEs.
