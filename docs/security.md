# Security Guide — Credentials, Scanning & Incident Response

## 1. Gemini API Key Handling

- The application reads `GEMINI_API_KEY` **exclusively** through `src.config.require_gemini_api_key()`.
- Already-set process environment variables take precedence over local `.env` (`load_dotenv(..., override=False)`).
- `.env` loading is intended **only for local development**; offline commands (`pytest`, `python -m src.health`, `ingest --dry-run`) never require a key.
- In production deployments, inject `GEMINI_API_KEY` via the runtime environment or a managed secret store (do not deploy `.env` files to servers or containers).
- Credentials are never serialized into `AppConfig.safe_dict()`, health output, reports, URLs, CLI arguments, or exception messages. `src.logging_utils.SecretRedactingFilter` strips key/token patterns from log records and tracebacks.

## 2. Mandatory Key Rotation Procedure (Pre-Publication Checkpoint)

> Any legacy archive that previously bundled `.env` or `.env.txt` must be treated as a **potential credential exposure**. Complete these steps manually before making the repository public or sharing externally:

1. Open Google AI Studio's API keys page in your browser.
2. Generate a **new** Gemini API key in the intended Google project.
3. Restrict the key strictly to the Gemini API (and any appropriate quota/billing limits).
4. Open your local `.env` file directly in your secure local editor and update `GEMINI_API_KEY` with the new key.
5. **Never** paste the key into chat prompts, AI assistants, terminal command arguments, screenshots, pull requests, or GitHub issues.
6. Verify locally that the app reads a non-empty key **without displaying its value**:
   ```powershell
   .\.venv\Scripts\python.exe -c "from pathlib import Path; from src.config import require_gemini_api_key; print('KEY_LOADED:', bool(require_gemini_api_key(Path('.'))))"
   ```
7. Run an explicitly authorized live Gemini smoke test that prints only pass/fail and the model name.
8. Only **after** the replacement key is verified, revoke/delete the old API key in Google AI Studio (revoke immediately instead if compromise is confirmed).
9. Delete obsolete local credential copies such as `.env.txt` once the new `.env` is confirmed working.

## 3. GitHub Secrets & CI Policy

- Ordinary CI workflows (`.github/workflows/ci.yml`) **never** receive `GEMINI_API_KEY` and run 100% offline with mocked clients.
- Least-privilege token scope: `permissions: contents: read` with `GITLEAKS_ENABLE_COMMENTS: "false"`, `GITLEAKS_ENABLE_SUMMARY: "false"`, and `GITLEAKS_ENABLE_UPLOAD_ARTIFACT: "false"` (no `pull-requests: write` required).
- `.gitignore` defaults to ignoring `metadata/*` except `metadata/README.md` and `metadata/videos.example.csv`.
- Never use `pull_request_target` with untrusted code, never use `secrets: inherit`, and never echo environment variables in CI.
- Third-party GitHub Actions are pinned to full-length verified commit SHAs.

## 4. Secret Scanning (Gitleaks)

Run Gitleaks locally before staging, committing, or publishing archives (always with `--redact` so findings never print secret values):

```powershell
# Scan working tree (respecting .gitignore)
gitleaks dir --redact .

# Scan staged changes
gitleaks protect --staged --redact

# Scan complete Git history
gitleaks git --redact .
```

Report only file path, rule ID, commit ID, finding category, and redaction status — never raw secret values. Do not add broad allowlists that could suppress real keys.

## 5. Incident Response (If a Key Is Exposed)

1. Immediately revoke/delete the exposed key in Google AI Studio.
2. Generate a restricted replacement key and update local/production secret stores.
3. Audit Google Cloud / AI Studio billing and usage logs for unexpected traffic.
4. Confirm whether the key entered Git history or any archive; if it entered Git history, rotate first, then purge the history safely (do not rely on a follow-up delete commit alone).
5. Re-run `gitleaks git --redact .` and `scripts\package_poc.ps1` verification before pushing.

## 6. Dependency Security Findings & Remediation

`pip-audit` identified **13 unfixed upstream advisories across 2 packages** in the initial environment:
- **`chromadb==1.5.9`**: `PYSEC-2026-311` (`CVE-2026-45829`), `PYSEC-2026-3814` (`CVE-2026-45833`), `PYSEC-2026-3815` (`CVE-2026-45831`), `PYSEC-2026-3813` (`CVE-2026-45830`) — no upstream fix version available as of audit date.
- **`orjson==3.13.0`** (transitive dependency of `chromadb` only): `PYSEC-2026-4403`, `PYSEC-2026-4404` (`CVE-2026-111186`), `PYSEC-2026-4405` (`CVE-2026-111189`), `PYSEC-2026-4406` — no upstream fix version available as of audit date.

**Smallest safe remediation applied:** `chromadb` is unused by the default `sqlite_numpy` backend (and blocked by Windows Application Control on some Windows hosts). It was moved from core `dependencies` to `[project.optional-dependencies] chromadb`, and `numpy>=2.0.0` was declared explicitly. **Do not** install the optional `chromadb` extra in networked/untrusted environments until upstream patches are released. No vulnerabilities were suppressed or hidden.
