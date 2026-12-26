"""Read-only system health check CLI (`python -m src.health`).

Strictly avoids reading, logging, or exposing any secret values or .env files.
Verifies config validity, vector DB integrity/compatibility, embedding manifest
readability, MarkItDown transcript files on disk, and baseline backups.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from src.config import load_config
from src.embedder import load_manifest
from src.vector_store import open_vector_store


def run_health_check(base_dir: Path | None = None) -> dict[str, Any]:
    """Execute non-destructive health checks across all local POC subsystems."""
    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    checks: dict[str, Any] = {}
    issues: list[str] = []

    # 1. Config check (do NOT call load_dotenv to avoid touching .env files during health checks)
    try:
        cfg = load_config(root, load_env_file=False)
        checks["config"] = {"status": "healthy", "settings": cfg.safe_dict()}
    except Exception as exc:
        checks["config"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        issues.append("config_invalid")
        return {"overall_status": "error", "issues": issues, "checks": checks}

    # 2. Vector store read-only health check
    try:
        store = open_vector_store(
            cfg.resolved_vector_db_dir,
            collection_name=cfg.collection_name,
            expected_dim=cfg.embedding_dim,
            model_name=cfg.embedding_model,
            prefer_backend=cfg.vector_backend,
            task_config=cfg.embedding_task_config,
            busy_timeout_ms=cfg.sqlite_busy_timeout_ms,
            read_only=True,
        )
        vs_health = store.health_check()
        checks["vector_store"] = vs_health
        if vs_health.get("status") != "healthy":
            issues.append(f"vector_store_{vs_health.get('status')}")
    except Exception as exc:
        checks["vector_store"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        issues.append("vector_store_error")

    # 3. Embedding manifest readability
    manifest_path = root / "chunks" / "embedding_manifest.json"
    if manifest_path.exists():
        try:
            manifest = load_manifest(manifest_path)
            checks["embedding_manifest"] = {
                "status": "healthy",
                "path": str(manifest_path.as_posix()),
                "schema_version": manifest.get("schema_version", "legacy_v1"),
                "cached_keys": len(manifest.get("embeddings") or {}),
                "api_calls_total": manifest.get("api_calls_total"),
            }
        except Exception as exc:
            checks["embedding_manifest"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            issues.append("embedding_manifest_corrupted")
    else:
        checks["embedding_manifest"] = {"status": "missing"}
        issues.append("embedding_manifest_missing")

    # 4. MarkItDown files & status ledger
    md_dir = root / "transcripts" / "markitdown"
    md_files = sorted(p for p in md_dir.glob("*.md")) if md_dir.is_dir() else []
    status_path = root / "reports" / "markitdown_ingestion_status.json"
    status_summary: dict[str, Any] = {}
    if status_path.exists():
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
            status_summary = {
                "total_tracked": st.get("total_tracked"),
                "total_succeeded": st.get("total_succeeded"),
                "total_failed": st.get("total_failed"),
            }
        except Exception:
            status_summary = {"error": "unreadable_status_json"}
            issues.append("markitdown_status_unreadable")
    checks["markitdown_corpus"] = {
        "status": "healthy" if md_files else "degraded",
        "markdown_file_count": len(md_files),
        "status_ledger": status_summary,
    }
    if not md_files:
        issues.append("markitdown_corpus_empty")

    # 5. Backup verification
    backup_dir = root / "backups"
    backups = sorted(backup_dir.glob("*.sqlite")) if backup_dir.is_dir() else []
    backup_info: list[dict[str, Any]] = []
    for bp in backups:
        try:
            with closing(sqlite3.connect(f"file:{bp}?mode=ro", uri=True)) as conn:
                integ = conn.execute("PRAGMA integrity_check").fetchone()[0]
                cnt = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            backup_info.append({"name": bp.name, "size_bytes": bp.stat().st_size, "integrity": integ, "row_count": cnt})
        except Exception as exc:
            backup_info.append({"name": bp.name, "error": str(exc)})
            issues.append("backup_unreadable")
    checks["backups"] = {
        "status": "healthy" if backup_info and all(b.get("integrity") == "ok" for b in backup_info) else "warning",
        "count": len(backup_info),
        "files": backup_info,
    }

    overall = (
        "healthy"
        if not issues
        else ("degraded" if not any("error" in i or "invalid" in i for i in issues) else "error")
    )
    return {"overall_status": overall, "issues": issues, "checks": checks}


def main() -> int:
    report = run_health_check()
    print(json.dumps(report, indent=2))
    return 0 if report["overall_status"] in {"healthy"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
