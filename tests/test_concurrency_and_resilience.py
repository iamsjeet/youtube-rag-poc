"""Offline regression tests for race-safe locking, concurrent ingestion, and API resilience.

Uses Windows-spawn-safe top-level multiprocessing workers and strictly mocked
Gemini calls (zero live network access, zero mutations to the live 416-vector DB).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AppConfig
from src.embedder import embed_chunks_resumable, embed_query, embed_single_text
from src.exceptions import (
    AuthError,
    EmbeddingError,
    QuotaExhaustedError,
    TransientAPIError,
    TravelRAGError,
)
from src.ingest import (
    INGESTION_LOCK_FILENAME,
    discover_sources_for_all_videos,
    ingest_selected_sources,
    load_ingestion_ledger,
)
from src.io_utils import (
    _os_recovery_guard,
    _release_if_owner,
    _try_recover_stale_lock,
    diagnose_lock,
    file_lock,
)
from src.service import make_gemini_generate_fn
from src.vector_store import SqliteNumpyVectorStore

# ─── Top-level multiprocessing helpers (picklable under Windows 'spawn') ─────


def _mp_stale_recovery_worker(lock_path_str: str, result_queue: multiprocessing.Queue, worker_id: int) -> None:
    lock_path = Path(lock_path_str)
    with file_lock(lock_path, timeout_seconds=10.0, poll_seconds=0.02, recover_stale=True) as token:
        enter_ns = time.time_ns()
        time.sleep(0.08)
        exit_ns = time.time_ns()
        result_queue.put((worker_id, os.getpid(), token, enter_ns, exit_ns))


def _mp_mutual_exclusion_worker(
    lock_path_str: str,
    iterations: int,
    result_queue: multiprocessing.Queue,
    worker_id: int,
) -> None:
    lock_path = Path(lock_path_str)
    intervals: list[tuple[int, int, int]] = []
    for _ in range(iterations):
        with file_lock(lock_path, timeout_seconds=15.0, poll_seconds=0.01, recover_stale=True):
            enter_ns = time.time_ns()
            time.sleep(0.03)
            exit_ns = time.time_ns()
            intervals.append((worker_id, enter_ns, exit_ns))
    result_queue.put(intervals)


def _mp_hold_live_lock(
    lock_path_str: str, acquired_evt: multiprocessing.Event, release_evt: multiprocessing.Event
) -> None:
    with file_lock(Path(lock_path_str), timeout_seconds=10.0, poll_seconds=0.01):
        acquired_evt.set()
        release_evt.wait(timeout=25.0)


def _mp_hold_recovery_guard_until_killed(guard_path_str: str, acquired_evt: multiprocessing.Event) -> None:
    with _os_recovery_guard(Path(guard_path_str)) as acquired:
        if not acquired:
            raise RuntimeError("Failed to acquire recovery guard in child process")
        acquired_evt.set()
        # Hold guard until parent violently terminates this process (simulating crash)
        time.sleep(30.0)


class _MpFakeEmbedModels:
    def embed_content(self, model, contents, config):
        time.sleep(0.15)  # Force lock contention across independent OS processes
        vec = [1.0, 0.0, 0.0, 0.0] if "Alpha" in contents else [0.0, 1.0, 0.0, 0.0]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])


def _mp_ingest_worker(
    base_dir_str: str,
    video_id: str,
    result_queue: multiprocessing.Queue,
) -> None:
    base_dir = Path(base_dir_str)
    os.environ["GEMINI_EMBEDDING_DIM"] = "4"
    os.environ["EMBEDDING_PACING_SECONDS"] = "0.0"
    os.environ["VECTOR_DB_DIR"] = str(base_dir / "vector_db")
    os.environ["VECTOR_COLLECTION_NAME"] = "tripzy_mp_test"

    local_store = SqliteNumpyVectorStore(
        base_dir / "vector_db",
        collection_name="tripzy_mp_test",
        expected_dim=4,
        model_name="gemini-embedding-2",
    )
    fake_client = SimpleNamespace(models=_MpFakeEmbedModels())
    res = ingest_selected_sources(
        base_dir,
        video_ids=[video_id],
        client=fake_client,
        store=local_store,
        collection_name="tripzy_mp_test",
        lock_timeout_seconds=20.0,
    )
    result_queue.put((video_id, os.getpid(), res))


# ─── 1. Race-Safe File Locking Tests ─────────────────────────────────────────


def test_remote_host_lock_never_evicted_by_age_alone(tmp_path: Path) -> None:
    lk = tmp_path / ".remote.lock"
    lk.write_text(
        json.dumps(
            {
                "token": "tok_remote",
                "pid": 99999999,
                "hostname": "definitely-another-host-xyz.invalid",
                "created_at_epoch": time.time() - 86400.0,
            }
        ),
        encoding="utf-8",
    )
    diag = diagnose_lock(lk, stale_after_seconds=1.0)
    assert diag["exists"] is True
    assert diag["stale"] is False
    assert diag["reason"] == "remote_host_unverified"
    assert _try_recover_stale_lock(lk, stale_after_seconds=1.0) is False
    assert lk.exists()


def test_original_owner_cannot_release_replaced_lock(tmp_path: Path) -> None:
    lk = tmp_path / ".owner.lock"
    lk.write_text(
        json.dumps(
            {"token": "tok_new_owner", "pid": os.getpid(), "hostname": "local", "created_at_epoch": time.time()}
        ),
        encoding="utf-8",
    )
    # Original owner tries to release using its old token -> MUST NOT remove replacement!
    assert _release_if_owner(lk, "tok_old_owner") is False
    assert lk.exists()
    assert json.loads(lk.read_text(encoding="utf-8"))["token"] == "tok_new_owner"

    # Correct owner releases cleanly
    assert _release_if_owner(lk, "tok_new_owner") is True
    assert not lk.exists()


def test_mp_simultaneous_stale_recovery_and_no_overlap(tmp_path: Path) -> None:
    lk = tmp_path / ".stale_mp.lock"
    lk.write_text(
        json.dumps({"token": "dead_tok", "pid": 99999999, "created_at_epoch": time.time() - 60}),
        encoding="utf-8",
    )
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_mp_stale_recovery_worker, args=(str(lk), q, i)) for i in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        assert p.exitcode == 0

    rows = [q.get(timeout=2) for _ in range(4)]
    tokens = {r[2] for r in rows}
    assert len(tokens) == 4  # Every process got its own unique token
    # Verify zero overlap across all 4 recovered critical sections
    intervals = sorted((r[3], r[4], r[0]) for r in rows)
    for (_, prev_end, _), (curr_start, _, _) in zip(intervals, intervals[1:]):
        assert curr_start >= prev_end
    assert not lk.exists()


def test_mp_recovery_does_not_remove_newly_acquired_live_lock(tmp_path: Path) -> None:
    lk = tmp_path / ".live_vs_recover.lock"
    ctx = multiprocessing.get_context("spawn")
    acquired = ctx.Event()
    release = ctx.Event()
    holder = ctx.Process(target=_mp_hold_live_lock, args=(str(lk), acquired, release))
    holder.start()
    try:
        assert acquired.wait(timeout=15.0)
        # Simultaneous recovery attempt MUST leave the live holder's lock intact!
        assert _try_recover_stale_lock(lk, stale_after_seconds=0.0) is False
        assert lk.exists()
        orig_tok = json.loads(lk.read_text(encoding="utf-8"))["token"]
        # Even diagnosing with stale_after_seconds=0 must report NOT stale!
        assert diagnose_lock(lk, stale_after_seconds=0.0)["stale"] is False
        assert json.loads(lk.read_text(encoding="utf-8"))["token"] == orig_tok
    finally:
        release.set()
        holder.join(timeout=10)
        assert holder.exitcode == 0
    assert not lk.exists()


def test_mp_mutual_exclusion_zero_overlapping_critical_sections(tmp_path: Path) -> None:
    lk = tmp_path / ".mutex.lock"
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_mp_mutual_exclusion_worker, args=(str(lk), 3, q, i)) for i in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    all_intervals: list[tuple[int, int, int]] = []
    for _ in range(4):
        for wid, start_ns, end_ns in q.get(timeout=2):
            all_intervals.append((start_ns, end_ns, wid))
    assert len(all_intervals) == 12
    all_intervals.sort(key=lambda x: x[0])
    for (_, prev_end, _), (curr_start, _, _) in zip(all_intervals, all_intervals[1:]):
        assert curr_start >= prev_end
    assert not lk.exists()


def test_mp_crashed_recovery_guard_released_by_os_and_recovers_stale_lock(tmp_path: Path) -> None:
    """Terminating a process holding the recovery guard must NOT permanently block recovery."""
    lk = tmp_path / ".crash_guard.lock"
    guard_path = tmp_path / f".{lk.name}.recovery.guard"
    lk.write_text(
        json.dumps({"token": "dead_owner_tok", "pid": 99999999, "created_at_epoch": time.time() - 60}),
        encoding="utf-8",
    )
    ctx = multiprocessing.get_context("spawn")
    guard_held = ctx.Event()
    victim = ctx.Process(target=_mp_hold_recovery_guard_until_killed, args=(str(guard_path), guard_held))
    victim.start()
    assert guard_held.wait(timeout=15.0)

    # While child holds OS recovery guard, another process MUST see it busy (cannot bypass guard!)
    assert _try_recover_stale_lock(lk) is False
    assert lk.exists()

    # Simulate abrupt crash while holding recovery guard
    victim.terminate()
    victim.join(timeout=10)
    assert victim.exitcode != 0 or not victim.is_alive()

    # OS kernel must have released the guard -> recovery immediately succeeds and acquires lock!
    with file_lock(lk, timeout_seconds=5.0, poll_seconds=0.02, recover_stale=True) as new_tok:
        assert new_tok != "dead_owner_tok"
        assert lk.exists()
    assert not lk.exists()


def test_mp_concurrent_ingestion_preserves_ledger_db_and_manifest(tmp_path: Path) -> None:
    """Two independent OS processes ingesting different videos must preserve all state."""
    (tmp_path / "metadata").mkdir()
    (tmp_path / "transcripts" / "markitdown").mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    (tmp_path / "chunks").mkdir()
    (tmp_path / "vector_db").mkdir()

    (tmp_path / "metadata" / "videos.csv").write_text(
        "video_id,canonical_url,title,channel_name,declared_audio_language,manual_caption_languages,auto_caption_languages_count\n"
        "VidAlpha111,https://youtu.be/VidAlpha111,Alpha Trip,Ch,en,en,1\n"
        "VidBeta2222,https://youtu.be/VidBeta2222,Beta Trip,Ch,en,en,1\n",
        encoding="utf-8",
    )
    body = (
        "# Trip\n- **Video ID:** `{vid}`\n\n## Transcript\n"
        + "We visited peaceful mountains, tried local tea, and walked along river trails in the morning. " * 4
    )
    (tmp_path / "transcripts" / "markitdown" / "VidAlpha111.md").write_text(
        body.format(vid="VidAlpha111"), encoding="utf-8"
    )
    (tmp_path / "transcripts" / "markitdown" / "VidBeta2222.md").write_text(
        body.format(vid="VidBeta2222"), encoding="utf-8"
    )

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    p1 = ctx.Process(target=_mp_ingest_worker, args=(str(tmp_path), "VidAlpha111", q))
    p2 = ctx.Process(target=_mp_ingest_worker, args=(str(tmp_path), "VidBeta2222", q))
    p1.start()
    p2.start()
    p1.join(timeout=30)
    p2.join(timeout=30)
    assert p1.exitcode == 0 and p2.exitcode == 0

    out = [q.get(timeout=2) for _ in range(2)]
    assert {r[0] for r in out} == {"VidAlpha111", "VidBeta2222"}
    assert len({r[1] for r in out}) == 2  # Truly distinct OS PIDs
    assert all(r[2]["processed_sources"] == 1 for r in out)

    ledger = load_ingestion_ledger(tmp_path / "metadata" / "ingestion_ledger.json")
    assert {v["video_id"] for v in ledger["sources"].values()} == {"VidAlpha111", "VidBeta2222"}
    total_chunks_expected = sum(v["chunk_count"] for v in ledger["sources"].values())

    store = SqliteNumpyVectorStore(
        tmp_path / "vector_db",
        collection_name="tripzy_mp_test",
        expected_dim=4,
        model_name="gemini-embedding-2",
        read_only=True,
    )
    assert store.count() == total_chunks_expected
    all_ids = store.all_chunk_ids()
    assert len(all_ids) == total_chunks_expected  # Zero duplicate IDs
    db_vids = {h["metadata"]["video_id"] for h in store.query([1.0, 0.0, 0.0, 0.0], top_k=10)}
    assert db_vids == {"VidAlpha111", "VidBeta2222"}

    manifest = json.loads((tmp_path / "chunks" / "embedding_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["embeddings"]) == total_chunks_expected
    assert manifest["api_calls_total"] == total_chunks_expected  # Zero lost manifest updates!


# ─── 2. Concurrent Ingestion Ledger Protection ───────────────────────────────


def test_concurrent_ingestion_preserves_both_sources_and_ledger(tmp_path: Path) -> None:
    (tmp_path / "metadata").mkdir()
    (tmp_path / "transcripts" / "markitdown").mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    (tmp_path / "chunks").mkdir()
    (tmp_path / "vector_db").mkdir()

    (tmp_path / "metadata" / "videos.csv").write_text(
        "video_id,canonical_url,title,channel_name,declared_audio_language,manual_caption_languages,auto_caption_languages_count\n"
        "VidAlpha111,https://youtu.be/VidAlpha111,Alpha Trip,Ch,en,en,1\n"
        "VidBeta2222,https://youtu.be/VidBeta2222,Beta Trip,Ch,en,en,1\n",
        encoding="utf-8",
    )
    body = (
        "# Trip\n- **Video ID:** `{vid}`\n\n## Transcript\n"
        + "We visited peaceful mountains, tried local tea, and walked along river trails in the morning. " * 4
    )
    (tmp_path / "transcripts" / "markitdown" / "VidAlpha111.md").write_text(
        body.format(vid="VidAlpha111"), encoding="utf-8"
    )
    (tmp_path / "transcripts" / "markitdown" / "VidBeta2222.md").write_text(
        body.format(vid="VidBeta2222"), encoding="utf-8"
    )

    store = SqliteNumpyVectorStore(tmp_path / "vector_db", expected_dim=4, model_name="gemini-embedding-2")

    class SlowFakeModels:
        def embed_content(self, model, contents, config):
            time.sleep(0.15)  # Force lock contention if serialization were absent
            vec = [1.0, 0.0, 0.0, 0.0] if "Alpha" in contents else [0.0, 1.0, 0.0, 0.0]
            return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])

    fake_client = SimpleNamespace(models=SlowFakeModels())
    errors: list[Exception] = []
    results: list[dict] = []

    def run_one(vid: str) -> None:
        try:
            # Separate store instance per run mirrors independent CLI processes
            local_store = SqliteNumpyVectorStore(
                tmp_path / "vector_db", expected_dim=4, model_name="gemini-embedding-2"
            )
            with patch(
                "src.ingest.load_config",
                return_value=AppConfig(
                    base_dir=tmp_path,
                    embedding_dim=4,
                    embedding_pacing_seconds=0.0,
                ),
            ):
                res = ingest_selected_sources(
                    tmp_path,
                    video_ids=[vid],
                    client=fake_client,
                    store=local_store,
                    lock_timeout_seconds=15.0,
                )
                results.append(res)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_one, args=("VidAlpha111",))
    t2 = threading.Thread(target=run_one, args=("VidBeta2222",))
    t1.start()
    t2.start()
    t1.join(timeout=20)
    t2.join(timeout=20)

    assert not errors
    assert len(results) == 2
    assert all(r["processed_sources"] == 1 for r in results)

    ledger = load_ingestion_ledger(tmp_path / "metadata" / "ingestion_ledger.json")
    led_vids = {v["video_id"] for v in ledger["sources"].values()}
    assert led_vids == {"VidAlpha111", "VidBeta2222"}

    assert store.count() == 2
    db_vids = {h["metadata"]["video_id"] for h in store.query([1.0, 0.0, 0.0, 0.0], top_k=5)}
    assert db_vids == {"VidAlpha111", "VidBeta2222"}

    # Read-only dry-run inventory MUST succeed even while global ingestion lock is held!
    with file_lock(tmp_path / "metadata" / INGESTION_LOCK_FILENAME, timeout_seconds=2.0):
        inv = discover_sources_for_all_videos(tmp_path)
        assert inv["summary"]["total_videos"] == 2
        assert inv["summary"]["with_usable_source"] == 2


# ─── 3. Centralized API Timeout & Retry Wiring Tests ─────────────────────────


def test_embedder_timeout_retry_after_and_fail_fast_wiring(tmp_path: Path) -> None:
    seen_timeouts: list[int | None] = []
    sleeps: list[float] = []

    class CaptureModels:
        def __init__(self, script: list) -> None:
            self.script = list(script)
            self.calls = 0

        def embed_content(self, model, contents, config):
            self.calls += 1
            hp = getattr(config, "http_options", None)
            seen_timeouts.append(getattr(hp, "timeout", None))
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            return SimpleNamespace(embeddings=[SimpleNamespace(values=step)])

    # A. 503 followed by success propagates timeout_seconds -> timeout ms
    m503 = CaptureModels([RuntimeError("503 UNAVAILABLE"), [0.1, 0.2, 0.3, 0.4]])
    with patch("src.embedder.time.sleep", side_effect=lambda s: sleeps.append(s)):
        vec = embed_single_text(
            SimpleNamespace(models=m503),
            "hello",
            dim=4,
            max_retries=2,
            base_delay=1.5,
            max_delay=5.0,
            timeout_seconds=12.5,
        )
    assert vec == [0.1, 0.2, 0.3, 0.4]
    assert seen_timeouts == [12500, 12500]
    assert len(sleeps) == 1 and 1.5 <= sleeps[0] <= 3.0

    # B. embed_chunks_resumable forwards timeout, max_retries, base_delay, max_delay
    sleeps.clear()
    seen_timeouts.clear()
    m_batch = CaptureModels([RuntimeError("429 RESOURCE_EXHAUSTED retry in 3.5s"), [0.5, 0.5, 0.5, 0.5]])
    manifest = tmp_path / "m.json"
    chunks = [{"chunk_id": "c1", "title": "T", "text": "body", "content_hash": "h1"}]
    with patch("src.embedder.time.sleep", side_effect=lambda s: sleeps.append(s)):
        vecs, _ = embed_chunks_resumable(
            chunks,
            manifest,
            SimpleNamespace(models=m_batch),
            dim=4,
            sleep_seconds=0.0,
            max_retries=2,
            base_delay=1.0,
            max_delay=10.0,
            timeout_seconds=7.0,
        )
    assert len(vecs) == 1
    assert seen_timeouts == [7000, 7000]
    assert len(sleeps) == 1 and 3.5 <= sleeps[0] <= 6.5

    # C. Configured max_retries=2 caps at exactly 3 total attempts (2 sleeps) and obeys max_delay
    sleeps.clear()
    m_exhaust = CaptureModels([RuntimeError("503"), RuntimeError("503"), RuntimeError("503")])
    with patch("src.embedder.time.sleep", side_effect=lambda s: sleeps.append(s)):
        with pytest.raises(TransientAPIError):
            embed_single_text(
                SimpleNamespace(models=m_exhaust),
                "hello",
                dim=4,
                max_retries=2,
                base_delay=5.0,
                max_delay=4.0,
                timeout_seconds=9.0,
            )
    assert m_exhaust.calls == 3 and len(sleeps) == 2 and all(s <= 4.0 for s in sleeps)

    # D. Auth, daily quota, and invalid input fail fast with 1 call and 0 retries
    for exc_obj, expected_err in (
        (RuntimeError("401 API_KEY_INVALID"), AuthError),
        (RuntimeError("429 RESOURCE_EXHAUSTED per day quota exceeded"), QuotaExhaustedError),
        (RuntimeError("400 INVALID_ARGUMENT bad input"), EmbeddingError),
    ):
        mf = CaptureModels([exc_obj])
        with pytest.raises(expected_err):
            embed_single_text(SimpleNamespace(models=mf), "hello", dim=4, max_retries=4, timeout_seconds=5.0)
        assert mf.calls == 1

    # E. embed_query forwards AppConfig timeout & retries
    seen_timeouts.clear()
    mq = CaptureModels([[0.2, 0.2, 0.2, 0.2]])
    with patch(
        "src.embedder.load_config",
        return_value=AppConfig(
            base_dir=tmp_path,
            embedding_dim=4,
            api_timeout_seconds=18.0,
            max_retries=2,
        ),
    ):
        qv = embed_query("where to stay?", client=SimpleNamespace(models=mq), base_dir=tmp_path)
    assert qv == [0.2, 0.2, 0.2, 0.2] and seen_timeouts == [18000]


def test_generation_timeout_retries_and_fail_fast() -> None:
    seen_timeouts: list[int | None] = []
    sleeps: list[float] = []

    class CaptureGenModels:
        def __init__(self, script: list) -> None:
            self.script = list(script)
            self.calls = 0

        def generate_content(self, model, contents, config):
            self.calls += 1
            hp = getattr(config, "http_options", None)
            seen_timeouts.append(getattr(hp, "timeout", None))
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            return SimpleNamespace(text=step, usage_metadata=None)

    # 1. Temporary 503 then success propagates timeout ms
    g503 = CaptureGenModels([RuntimeError("503 service unavailable"), '{"answer":"ok"}'])
    fn1 = make_gemini_generate_fn(
        SimpleNamespace(models=g503),
        "gemini-3.5-flash-lite",
        0.1,
        timeout_seconds=14.0,
        max_retries=2,
        base_delay=1.0,
        max_delay=5.0,
    )
    with patch("src.service.time.sleep", side_effect=lambda s: sleeps.append(s)):
        txt, _ = fn1("prompt", True)
    assert txt == '{"answer":"ok"}'
    assert seen_timeouts == [14000, 14000]
    assert len(sleeps) == 1

    # 2. 429 with retry-after respects retry delay
    sleeps.clear()
    g429 = CaptureGenModels([RuntimeError("429 RESOURCE_EXHAUSTED retry in 4.0s"), '{"answer":"ok"}'])
    fn2 = make_gemini_generate_fn(
        SimpleNamespace(models=g429),
        "gemini-3.5-flash-lite",
        0.1,
        timeout_seconds=10.0,
        max_retries=2,
        base_delay=0.5,
        max_delay=10.0,
    )
    with patch("src.service.time.sleep", side_effect=lambda s: sleeps.append(s)):
        txt, _ = fn2("prompt", True)
    assert txt == '{"answer":"ok"}'
    assert len(sleeps) == 1 and 4.0 <= sleeps[0] <= 7.0

    # 3. Auth, daily quota, invalid input fail fast with 1 call (no retries)
    for exc_obj, expected_err in (
        (RuntimeError("403 PERMISSION_DENIED"), AuthError),
        (RuntimeError("429 RESOURCE_EXHAUSTED daily quota"), QuotaExhaustedError),
        (RuntimeError("400 INVALID_ARGUMENT"), TravelRAGError),
    ):
        gf = CaptureGenModels([exc_obj])
        fnf = make_gemini_generate_fn(
            SimpleNamespace(models=gf),
            "gemini-3.5-flash-lite",
            0.1,
            timeout_seconds=8.0,
            max_retries=3,
        )
        with pytest.raises(expected_err):
            fnf("prompt", True)
        assert gf.calls == 1

    # 4. Bounded retries exhaust cleanly with TransientAPIError
    sleeps.clear()
    gfail = CaptureGenModels([RuntimeError("503"), RuntimeError("503"), RuntimeError("503")])
    fn_ex = make_gemini_generate_fn(
        SimpleNamespace(models=gfail),
        "gemini-3.5-flash-lite",
        0.1,
        timeout_seconds=8.0,
        max_retries=2,
        base_delay=0.5,
        max_delay=2.0,
    )
    with patch("src.service.time.sleep", side_effect=lambda s: sleeps.append(s)):
        with pytest.raises(TransientAPIError):
            fn_ex("prompt", True)
    assert gfail.calls == 3 and len(sleeps) == 2 and all(s <= 2.0 for s in sleeps)
