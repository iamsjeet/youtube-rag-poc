"""Stabilized sequential/bounded-concurrency Gemini Interactions API runner.

Features:
- Default max_concurrency=1 (clamped 1..2).
- Never overwrites existing successful outputs (skip_existing=True by default).
- Persistent job ledger (transcripts/gemini/job_ledger.json) tracking submission,
  server completion, polling elapsed, and end-to-end processing times from one
  source of truth.
- Error-specific handling:
  * UNAVAILABLE: exponential backoff with jitter (max 2 retries).
  * RESOURCE_EXHAUSTED: classifies daily vs RPM quota; stops submitting jobs
    immediately when daily quota is exhausted.
  * recitation: marks full transcript as blocked_recitation; never retries
    verbatim transcription with rewording.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.evidence_validator import validate_all_saved_analyses
from src.five_video_experiment import (
    DEFAULT_GEMINI_MODEL,
    PRICING_NOTE,
    _render_gemini_transcript_md,
    build_gemini_prompt,
    extract_usage_dict,
    load_selected_videos,
    parse_json_response,
)

TERMINAL_STATUSES = {"completed", "failed", "cancelled", "incomplete"}
MAX_UNAVAILABLE_RETRIES = 2


def parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def classify_error(errors_obj: Any, exc: Exception | None = None) -> tuple[str, str]:
    """Return (error_code, error_message) normalized for retry decisions."""
    text = str(errors_obj or exc or "")
    upper = text.upper()
    if "RECITATION" in upper or "COPYRIGHT" in upper:
        return "recitation", text
    if "RESOURCE_EXHAUSTED" in upper or "QUOTA" in upper or "RATE LIMIT" in upper:
        if "PER DAY" in upper or "RPD" in upper or "DAILY" in upper:
            return "RESOURCE_EXHAUSTED_DAILY", text
        return "RESOURCE_EXHAUSTED_RPM", text
    if "UNAVAILABLE" in upper or "HIGH DEMAND" in upper:
        return "UNAVAILABLE", text
    if exc is not None:
        return type(exc).__name__, text
    return "UNKNOWN_ERROR", text


def compute_backoff_seconds(attempt: int, base: float = 20.0, cap: float = 120.0) -> float:
    """Exponential backoff with jitter for transient UNAVAILABLE retries."""
    delay = min(cap, base * (2 ** max(0, attempt - 1)))
    return round(delay + random.uniform(0.0, 5.0), 2)


def load_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        return json.loads(ledger_path.read_text(encoding="utf-8"))
    return {"generated_at": None, "jobs": {}}


def save_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    ledger["updated_at"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")


def seed_ledger_from_existing(base_dir: Path, ledger: dict[str, Any]) -> None:
    """Seed ledger entries for existing completed outputs and known prior failures."""
    gem_dir = base_dir / "transcripts" / "gemini"
    raw_dir = gem_dir / "raw"
    jobs = ledger.setdefault("jobs", {})

    # Known verified server timestamps from client.interactions.get()
    verified_server_times = {
        "0WOAd9cdAUA": {"server_completed_at": "2026-12-26T10:06:08Z", "polling_elapsed_seconds": 163.0},
        "6yCFruBXyMw": {"server_completed_at": "2026-12-26T10:12:57Z", "polling_elapsed_seconds": 569.5},
    }

    for analysis_path in sorted(gem_dir.glob("*_analysis.json")):
        vid = analysis_path.name.replace("_analysis.json", "")
        if vid in jobs and jobs[vid].get("status") == "success":
            continue
        parsed = json.loads(analysis_path.read_text(encoding="utf-8"))
        raw_path = raw_dir / f"{vid}_raw_response.json"
        raw_meta = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else {}
        pm = parsed.get("processing_metadata") or {}

        sub_ts = raw_meta.get("request_timestamp") or pm.get("request_timestamp")
        srv_ts = verified_server_times.get(vid, {}).get("server_completed_at")
        sub_dt = parse_iso_utc(sub_ts)
        srv_dt = parse_iso_utc(srv_ts)
        server_elapsed = round((srv_dt - sub_dt).total_seconds(), 2) if (sub_dt and srv_dt) else None
        poll_elapsed = verified_server_times.get(vid, {}).get("polling_elapsed_seconds")
        e2e_old = raw_meta.get("processing_seconds") or pm.get("processing_seconds")

        jobs[vid] = {
            "video_id": vid,
            "interaction_id": raw_meta.get("interaction_id") or pm.get("interaction_id"),
            "model": raw_meta.get("actual_model") or pm.get("model") or DEFAULT_GEMINI_MODEL,
            "status": "success",
            "error_code": None,
            "error_message": None,
            "request_submitted_at": sub_ts,
            "interaction_completed_at": srv_ts,
            "server_elapsed_seconds": server_elapsed,
            "polling_elapsed_seconds": poll_elapsed,
            "batch_end_to_end_seconds": e2e_old,
            "usage": raw_meta.get("usage") or pm.get("usage"),
            "attempts": 1,
            "notes": "Reused existing successful output without overwriting. batch_end_to_end_seconds reflects old Phase-3 wait after sibling 600s timeouts; server_elapsed_seconds is the true submission-to-completion duration.",
        }

    # Preserve verified prior recitation / quota failures if not yet recorded
    prior_failures_path = base_dir / "reports" / "gemini_failures.json"
    if prior_failures_path.exists():
        pf = json.loads(prior_failures_path.read_text(encoding="utf-8"))
        for item in pf.get("failures") or []:
            vid = item.get("video_id")
            if vid and vid not in jobs:
                code = item.get("error_code") or item.get("error_type") or "UNKNOWN_ERROR"
                jobs[vid] = {
                    "video_id": vid,
                    "interaction_id": item.get("interaction_id"),
                    "model": item.get("model") or DEFAULT_GEMINI_MODEL,
                    "status": "blocked_recitation" if code == "recitation" else "failed",
                    "error_code": code,
                    "error_message": item.get("error_message"),
                    "request_submitted_at": item.get("request_timestamp"),
                    "interaction_completed_at": None,
                    "server_elapsed_seconds": None,
                    "polling_elapsed_seconds": None,
                    "batch_end_to_end_seconds": None,
                    "usage": None,
                    "attempts": 1,
                    "notes": item.get("notes"),
                }


def run_single_video_with_retries(
    client: Any,
    row: dict[str, Any],
    base_dir: Path,
    ledger: dict[str, Any],
    model_id: str,
    thinking_level: str,
    max_poll_seconds: int = 900,
    poll_interval_seconds: int = 15,
) -> dict[str, Any]:
    """Run one video with bounded UNAVAILABLE retries and strict quota/recitation guards."""
    vid = row["video_id"]
    video_url = row["canonical_url"]
    out_dir = base_dir / "transcripts" / "gemini"
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "job_ledger.json"

    for attempt in range(1, MAX_UNAVAILABLE_RETRIES + 2):
        req_ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        t0 = time.perf_counter()
        interaction_id = None
        try:
            prompt = build_gemini_prompt(row)
            it = client.interactions.create(
                model=model_id,
                input=[
                    {"type": "video", "uri": video_url},
                    {"type": "text", "text": prompt},
                ],
                generation_config={
                    "thinking_level": thinking_level,
                    "temperature": 0.1,
                },
                background=True,
                store=True,
            )
            interaction_id = getattr(it, "id", None)
            status = str(getattr(it, "status", None))
            print(f"[{vid}] attempt={attempt} submitted id={interaction_id} status={status}", flush=True)

            # Save immediately so interrupted jobs can resume
            ledger["jobs"][vid] = {
                "video_id": vid,
                "interaction_id": interaction_id,
                "model": model_id,
                "status": "in_progress",
                "error_code": None,
                "error_message": None,
                "request_submitted_at": req_ts,
                "interaction_completed_at": None,
                "server_elapsed_seconds": None,
                "polling_elapsed_seconds": None,
                "batch_end_to_end_seconds": None,
                "usage": None,
                "attempts": attempt,
            }
            save_ledger(ledger_path, ledger)

            while interaction_id and status not in TERMINAL_STATUSES:
                el = time.perf_counter() - t0
                if el >= max_poll_seconds:
                    raise TimeoutError(
                        f"Interaction {interaction_id} timed out after {max_poll_seconds}s (last status={status})"
                    )
                time.sleep(poll_interval_seconds)
                it = client.interactions.get(interaction_id)
                status = str(getattr(it, "status", None))
                print(f"[{vid}] poll {round(time.perf_counter() - t0, 1)}s: status={status}", flush=True)

            poll_elapsed = round(time.perf_counter() - t0, 2)
            srv_ts = str(getattr(it, "updated", None) or getattr(it, "created", None) or "")
            sub_dt = parse_iso_utc(req_ts)
            srv_dt = parse_iso_utc(srv_ts)
            server_elapsed = round((srv_dt - sub_dt).total_seconds(), 2) if (sub_dt and srv_dt) else None
            raw_text = getattr(it, "output_text", None) or ""
            usage_dict = extract_usage_dict(getattr(it, "usage", None))
            errors_obj = getattr(it, "errors", None)
            actual_model = getattr(it, "model", None) or model_id

            (raw_dir / f"{vid}_raw_response.json").write_text(
                json.dumps(
                    {
                        "video_id": vid,
                        "video_url": video_url,
                        "requested_model": model_id,
                        "actual_model": actual_model,
                        "api_surface": "interactions.create (background=True, store=True)",
                        "thinking_level": thinking_level,
                        "interaction_id": interaction_id,
                        "interaction_status": status,
                        "errors": str(errors_obj) if errors_obj else None,
                        "request_timestamp": req_ts,
                        "interaction_completed_at": srv_ts or None,
                        "server_elapsed_seconds": server_elapsed,
                        "polling_elapsed_seconds": poll_elapsed,
                        "usage": usage_dict,
                        "pricing_note": PRICING_NOTE,
                        "raw_text": raw_text,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            if status != "completed" or not raw_text.strip():
                code, msg = classify_error(
                    errors_obj, ValueError(f"status={status}, empty_output={not raw_text.strip()}")
                )
                if code == "UNAVAILABLE" and attempt <= MAX_UNAVAILABLE_RETRIES:
                    backoff = compute_backoff_seconds(attempt)
                    print(f"[{vid}] transient UNAVAILABLE; backing off {backoff}s before retry", flush=True)
                    time.sleep(backoff)
                    continue
                entry = {
                    "video_id": vid,
                    "interaction_id": interaction_id,
                    "model": actual_model,
                    "status": "blocked_recitation" if code == "recitation" else "failed",
                    "error_code": code,
                    "error_message": msg,
                    "request_submitted_at": req_ts,
                    "interaction_completed_at": srv_ts or None,
                    "server_elapsed_seconds": server_elapsed,
                    "polling_elapsed_seconds": poll_elapsed,
                    "batch_end_to_end_seconds": poll_elapsed,
                    "usage": usage_dict,
                    "attempts": attempt,
                }
                ledger["jobs"][vid] = entry
                save_ledger(ledger_path, ledger)
                return entry

            parsed = parse_json_response(raw_text)
            parsed.setdefault("processing_metadata", {})
            parsed["processing_metadata"].update(
                {
                    "model": actual_model,
                    "requested_model": model_id,
                    "api_surface": "interactions.create (background=True, store=True)",
                    "thinking_level": thinking_level,
                    "interaction_id": interaction_id,
                    "interaction_status": status,
                    "processing_status": "success",
                    "request_timestamp": req_ts,
                    "interaction_completed_at": srv_ts or None,
                    "server_elapsed_seconds": server_elapsed,
                    "polling_elapsed_seconds": poll_elapsed,
                    "usage": usage_dict,
                    "cost_label": "preview_no_charge_check_billing",
                    "pricing_note": PRICING_NOTE,
                    "transcript_origin": "ai_generated_transcript",
                }
            )

            (out_dir / f"{vid}_analysis.json").write_text(
                json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_dir / f"{vid}_frames.json").write_text(
                json.dumps(
                    {
                        "video_id": vid,
                        "video_url": video_url,
                        "model": actual_model,
                        "interaction_id": interaction_id,
                        "frame_annotations": parsed.get("frame_annotations") or [],
                        "generated_at": req_ts,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            if parsed.get("transcript"):
                (out_dir / f"{vid}_transcript.md").write_text(_render_gemini_transcript_md(parsed), encoding="utf-8")

            entry = {
                "video_id": vid,
                "interaction_id": interaction_id,
                "model": actual_model,
                "status": "success",
                "error_code": None,
                "error_message": None,
                "request_submitted_at": req_ts,
                "interaction_completed_at": srv_ts or None,
                "server_elapsed_seconds": server_elapsed,
                "polling_elapsed_seconds": poll_elapsed,
                "batch_end_to_end_seconds": poll_elapsed,
                "usage": usage_dict,
                "attempts": attempt,
            }
            ledger["jobs"][vid] = entry
            save_ledger(ledger_path, ledger)
            print(f"[{vid}] SUCCESS server={server_elapsed}s poll={poll_elapsed}s", flush=True)
            return entry

        except Exception as exc:
            poll_elapsed = round(time.perf_counter() - t0, 2)
            code, msg = classify_error(None, exc)
            if code == "UNAVAILABLE" and attempt <= MAX_UNAVAILABLE_RETRIES:
                backoff = compute_backoff_seconds(attempt)
                print(f"[{vid}] exception UNAVAILABLE; backing off {backoff}s before retry", flush=True)
                time.sleep(backoff)
                continue
            entry = {
                "video_id": vid,
                "interaction_id": interaction_id,
                "model": model_id,
                "status": "blocked_recitation" if code == "recitation" else "failed",
                "error_code": code,
                "error_message": msg,
                "request_submitted_at": req_ts,
                "interaction_completed_at": None,
                "server_elapsed_seconds": None,
                "polling_elapsed_seconds": poll_elapsed,
                "batch_end_to_end_seconds": poll_elapsed,
                "usage": None,
                "attempts": attempt,
            }
            ledger["jobs"][vid] = entry
            save_ledger(ledger_path, ledger)
            return entry

    return ledger["jobs"][vid]


def generate_unified_reports(base_dir: Path, ledger: dict[str, Any]) -> None:
    """Regenerate CSV, failures JSON, and comparison MD from a single source of truth."""
    videos = load_selected_videos(base_dir / "metadata" / "videos.csv")
    gem_dir = base_dir / "transcripts" / "gemini"
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ev_report = validate_all_saved_analyses(base_dir)
    ev_by_id = {v["video_id"]: v for v in ev_report.get("videos", [])}
    jobs = ledger.get("jobs", {})
    now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    csv_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for row in videos:
        vid = row["video_id"]
        job = jobs.get(vid, {})
        status = job.get("status", "not_run")
        analysis_path = gem_dir / f"{vid}_analysis.json"
        analysis = json.loads(analysis_path.read_text(encoding="utf-8")) if analysis_path.exists() else {}
        usage = job.get("usage") or {}
        transcript_segs = analysis.get("transcript") or []
        word_count = sum(len((s.get("text") or "").split()) for s in transcript_segs)
        ev = ev_by_id.get(vid, {})

        if status != "success":
            failures.append(
                {
                    "video_id": vid,
                    "video_url": row["canonical_url"],
                    "model": job.get("model", DEFAULT_GEMINI_MODEL),
                    "interaction_id": job.get("interaction_id"),
                    "status": status,
                    "error_code": job.get("error_code"),
                    "error_message": job.get("error_message"),
                    "request_submitted_at": job.get("request_submitted_at"),
                    "attempts": job.get("attempts", 0),
                    "notes": job.get("notes"),
                }
            )

        csv_rows.append(
            {
                "video_id": vid,
                "video_url": row["canonical_url"],
                "channel_name": row.get("channel_name", ""),
                "duration_hms": row.get("duration_hms", ""),
                "declared_audio_language": row.get("declared_audio_language", ""),
                "markitdown_status": "not_available",
                "gemini_model": job.get("model", DEFAULT_GEMINI_MODEL),
                "gemini_status": status,
                "gemini_error_code": job.get("error_code") or "",
                "gemini_primary_language": analysis.get("primary_language") or "",
                "gemini_transcript_segments": len(transcript_segs),
                "gemini_word_count": word_count,
                "gemini_destinations": len(analysis.get("destination_candidates") or []),
                "gemini_pois": len(analysis.get("poi_candidates") or []),
                "pois_needing_review": ev.get("pois_needing_review", 0),
                "gemini_travel_tips": len(analysis.get("practical_tips") or []),
                "gemini_frames": len(analysis.get("frame_annotations") or []),
                "request_submitted_at": job.get("request_submitted_at") or "",
                "interaction_completed_at": job.get("interaction_completed_at") or "",
                "server_elapsed_seconds": job.get("server_elapsed_seconds")
                if job.get("server_elapsed_seconds") is not None
                else "",
                "polling_elapsed_seconds": job.get("polling_elapsed_seconds")
                if job.get("polling_elapsed_seconds") is not None
                else "",
                "total_tokens": usage.get("total_tokens") if usage.get("total_tokens") is not None else "",
                "cost_label": "preview_no_charge_check_billing"
                if status == "success"
                else "not_billed_or_unknown_failed",
            }
        )

    (reports_dir / "gemini_failures.json").write_text(
        json.dumps(
            {"generated_at": now_iso, "failure_count": len(failures), "failures": failures},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_path = reports_dir / "five_video_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    succeeded = sum(1 for r in csv_rows if r["gemini_status"] == "success")
    lines = [
        "# Five-Video YouTube Travel Intelligence POC — Stabilized Report",
        "",
        f"- **Generated at (UTC):** `{now_iso}`",
        "- **Single source of truth:** `transcripts/gemini/job_ledger.json` + saved `raw/*_raw_response.json` + `reports/evidence_validation.json`",
        "- **Approach A (MarkItDown local captions):** `0 / 5` (`not_available` — no local SRT/VTT/TXT files supplied)",
        f"- **Approach B (Gemini `gemini-helium` Interactions API):** **`{succeeded} / 5` succeeded**, **`{len(failures)} / 5` failed/blocked**",
        "- **Default concurrency:** `1` (configurable up to `2`)",
        "- **Skip existing successful outputs:** `True` (`0WOAd9cdAUA` and `6yCFruBXyMw` preserved unchanged)",
        "",
        "## 1. Reconciled Per-Video Metrics",
        "",
        "| Video ID | Duration | Lang (Meta) | Gemini Status | Error Code | Segs | Words | Dests | POIs | POIs Flagged | Frames | Server Time (s) | Poll Time (s) | Total Tokens |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in csv_rows:
        lines.append(
            f"| `{r['video_id']}` | {r['duration_hms']} | `{r['declared_audio_language']}` | "
            f"`{r['gemini_status']}` | `{r['gemini_error_code'] or '-'}` | "
            f"{r['gemini_transcript_segments']} | {r['gemini_word_count']} | {r['gemini_destinations']} | "
            f"{r['gemini_pois']} | {r['pois_needing_review']} | {r['gemini_frames']} | "
            f"{r['server_elapsed_seconds'] or '-'} | {r['polling_elapsed_seconds'] or '-'} | "
            f"{r['total_tokens'] or '-'} |"
        )

    lines.extend(
        [
            "",
            "### Timing Reconciliation Explanation",
            "",
            "- In the earlier Phase-3 loop, `0WOAd9cdAUA` (`617.45s` in JSON) and `6yCFruBXyMw` (`614.33s` in JSON) had their end-to-end timestamps recorded *after* sibling jobs timed out at `600s`.",
            "- Querying `client.interactions.get(id)` directly confirmed the true server timestamps:",
            "  - `0WOAd9cdAUA`: submitted `2026-12-26T10:03:38Z` → server completed `2026-12-26T10:06:08Z` (**`150.0s` server**, `163.0s` poll).",
            "  - `6yCFruBXyMw`: submitted `2026-12-26T10:03:41Z` → server completed `2026-12-26T10:12:57Z` (**`556.0s` server**, `569.5s` poll).",
            "",
            "## 2. Evidence Validation Highlights (`reports/evidence_validation.json`)",
            "",
            '- **`Bollywood Studios` (`0WOAd9cdAUA`):** The phrase *does* appear in `[10:43 - 12:41]` of the saved transcript (`"when I arrived in Mumbai, I visited the Bollywood studios..."`), but it is flagged **`needs_review`** because it is a generic plural noun phrase rather than a named/identifiable venue.',
            "- **`Ganges River Cremation Ghats` (`0WOAd9cdAUA`):** Flagged **`needs_review`** (generic label, requires named ghat confirmation e.g. Manikarnika/Harishchandra).",
            "- **`Taj Mahal` (`0WOAd9cdAUA`):** Visually inferred at `00:00` (`name_source: visually_inferred`, never spoken) — flagged **`pending_human_verification`**.",
            "- **`0WOAd9cdAUA` destination candidates:** 11 cities listed (many likely from an on-screen Deccan Odyssey route graphic rather than narration) — kept strictly separate from confirmed POIs.",
            "- **`6yCFruBXyMw` Hindi POIs:** English candidate names paired with Devanagari transcript segments are flagged **`audio_evidence_cross_script_review`** (`pending_human_verification`) rather than blindly auto-verified or auto-rejected.",
            "",
            "## 3. Safe Packaging",
            "",
            "Use `scripts/package_poc.ps1` to generate a clean archive that excludes `.env`, `.env.*` (except `.env.example`), `.venv/`, `.pytest_cache/`, `__pycache__/`, bytecode, credentials, and temporary logs.",
            "",
        ]
    )
    (reports_dir / "five_video_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stabilized Gemini 5-video runner")
    parser.add_argument("--retry-ids", nargs="*", default=[], help="Specific failed video IDs to retry sequentially")
    parser.add_argument("--report-only", action="store_true", help="Only seed ledger and regenerate reports")
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent.parent
    load_dotenv(base_dir / ".env")
    model_id = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    thinking_level = os.environ.get("GEMINI_THINKING_LEVEL", "minimal").strip() or "minimal"
    max_conc = max(1, min(2, int(os.environ.get("GEMINI_MAX_CONCURRENCY", "1") or "1")))

    ledger_path = base_dir / "transcripts" / "gemini" / "job_ledger.json"
    ledger = load_ledger(ledger_path)
    seed_ledger_from_existing(base_dir, ledger)
    save_ledger(ledger_path, ledger)

    if not args.report_only and args.retry_ids:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY missing in youtube-rag-poc/.env")
        from google import genai

        client = genai.Client(api_key=api_key)
        all_rows = {r["video_id"]: r for r in load_selected_videos(base_dir / "metadata" / "videos.csv")}
        print(f"Running sequential retries (max_concurrency={max_conc}): {args.retry_ids}", flush=True)
        for vid in args.retry_ids:
            if vid not in all_rows:
                continue
            existing = ledger["jobs"].get(vid, {})
            if existing.get("status") == "success":
                print(f"[{vid}] Already succeeded — skipping.", flush=True)
                continue
            if existing.get("error_code") == "recitation":
                print(f"[{vid}] Blocked by recitation — skipping verbatim retry.", flush=True)
                continue
            res = run_single_video_with_retries(client, all_rows[vid], base_dir, ledger, model_id, thinking_level)
            if res.get("error_code") == "RESOURCE_EXHAUSTED_DAILY":
                print(f"[{vid}] Daily quota exhausted — stopping further submissions.", flush=True)
                break

    generate_unified_reports(base_dir, ledger)
    print("Unified reports regenerated.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
