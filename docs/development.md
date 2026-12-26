# Development Guide

## 1. Prerequisites

- Python `>=3.11` (3.11 tested in CI matrix; 3.14 supported locally)
- [`uv`](https://docs.astral.sh/uv/) package manager
- Optional local security CLI: [`gitleaks`](https://github.com/gitleaks/gitleaks)

## 2. Environment Setup

```powershell
uv sync --locked --group dev
Copy-Item .env.example .env      # Only needed for optional live Gemini commands
Copy-Item metadata\videos.example.csv metadata\videos.csv  # Local dataset only
```

The offline test suite, linter, dependency audit, and source packager require **no** `GEMINI_API_KEY`, local transcripts, or SQLite database.

## 3. Quality & Security Checks

```powershell
# Offline test suite (zero live API calls)
uv run pytest tests -v

# Linting & formatting
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts

# Lockfile integrity & dependency vulnerability audit
uv lock --check
uv run python -m pip_audit

# Read-only health check (reports missing local corpus gracefully)
uv run python -m src.health

# Secret scan (redacted)
gitleaks dir --redact .
gitleaks git --redact .
```

## 4. Clean Source Packaging

`scripts/package_poc.ps1` uses a **fail-closed explicit allowlist** and writes ZIP entries strictly with POSIX forward slashes (`/`) so archives extract identically on Windows, Linux, and macOS. Generated corpora, databases, backups, reports, unapproved `metadata/` files, and `.env*` files (except `.env.example`) are excluded by construction. CI uploads the Windows-built archive and verifies POSIX extraction on Ubuntu.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package_poc.ps1
```

To include a new directory or file in future source archives, explicitly add it to the allowlist arrays in `scripts/package_poc.ps1` and verify the archive still passes all path, secret-pattern, and Gitleaks checks.

## 5. Branch & Pull Request Workflow

- Never commit directly to `main`, never use `git add .`, and never force-push.
- Create a short-lived branch from `main` (e.g., `chore/...`, `fix/...`, `feat/...`).
- Stage only explicitly reviewed source files (`git add <file>...`).
- Run `git status --short`, `git diff --cached --stat`, `git diff --cached --check`, and `gitleaks protect --staged --redact` before committing.
- Open a pull request against `main` and wait for required CI checks to pass before human review/merge.
