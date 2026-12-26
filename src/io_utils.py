"""Atomic file persistence and race-safe advisory file locking.

Locking guarantees (single-host local filesystem):
- Every acquisition generates a unique random ownership token stored alongside
  PID, hostname, and creation timestamp (`os.open(..., O_CREAT|O_EXCL)`).
- The file descriptor is flushed and closed immediately so Windows handles
  never interfere with safe atomic quarantine/replacement.
- On release, the lock file is removed ONLY if its current token still matches
  the releasing caller's token.
- Stale recovery acquires an exclusive recovery guard lock, re-reads and
  revalidates lock metadata immediately before quarantining (`os.replace`) and
  unlinking it, and NEVER removes a lock owned by a live local PID or an
  unverified remote hostname solely based on age.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def atomic_write_text(target: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text to a temp file in the target directory and atomically replace target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(target: Path, payload: Any, indent: int | None = 2) -> None:
    """Serialize JSON and write atomically via temp file + os.replace."""
    serialized = json.dumps(payload, indent=indent, ensure_ascii=False)
    atomic_write_text(target, serialized + "\n", encoding="utf-8")


def _is_pid_alive(pid: int) -> bool | None:
    """Check whether a local PID appears alive. Returns None if indeterminate."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            err = ctypes.windll.kernel32.GetLastError()
            if err == 87:  # ERROR_INVALID_PARAMETER -> does not exist
                return False
            if err == 5:  # ERROR_ACCESS_DENIED -> exists
                return True
            return None
        try:
            exit_code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return None
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None


def _read_lock_record(lock_path: Path) -> tuple[str | None, dict[str, Any]]:
    """Return (raw_text, parsed_metadata) for a lock file, or (None, {}) if absent/unreadable."""
    try:
        raw = lock_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, {}
    except OSError:
        return "", {"unreadable": True}

    stripped = raw.strip()
    meta: dict[str, Any] = {}
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                meta = obj
        except Exception:
            meta = {"corrupt": True}
    elif stripped.isdigit():
        meta = {"pid": int(stripped)}
    elif stripped:
        meta = {"corrupt": True}
    else:
        meta = {"corrupt": True}
    return raw, meta


def _release_if_owner(path: Path, expected_token: str) -> bool:
    """Remove `path` ONLY if its current stored ownership token matches `expected_token`.

    Retries briefly on Windows PermissionError/OSError caused when a waiting
    process concurrently opens `path` to inspect lock metadata.
    """
    for attempt in range(40):
        raw, meta = _read_lock_record(path)
        if raw is None:
            return False
        if meta.get("unreadable"):
            time.sleep(0.01)
            continue
        if meta.get("token") != expected_token:
            return False
        quarantine = path.parent / f".{path.name}.rel.{uuid.uuid4().hex}"
        try:
            raw_check, meta_check = _read_lock_record(path)
            if raw_check is None:
                return False
            if meta_check.get("unreadable"):
                time.sleep(0.01)
                continue
            if meta_check.get("token") != expected_token:
                return False
            os.replace(str(path), str(quarantine))
            _, q_meta = _read_lock_record(quarantine)
            if q_meta.get("token") != expected_token:
                try:
                    if not path.exists():
                        os.replace(str(quarantine), str(path))
                except OSError:
                    pass
                return False
            quarantine.unlink(missing_ok=True)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            try:
                quarantine.unlink(missing_ok=True)
            except OSError:
                pass
            time.sleep(0.01)
    return False


def _create_lock_file(path: Path, owner_meta: dict[str, Any]) -> bool:
    """Atomically create lock file via O_CREAT|O_EXCL, fsync, and close fd immediately."""
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
    except FileExistsError:
        return False
    try:
        data = (json.dumps(owner_meta) + "\n").encode("utf-8")
        os.write(fd, data)
        os.fsync(fd)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    return True


def diagnose_lock(lock_path: Path, stale_after_seconds: float | None = None) -> dict[str, Any]:
    """Inspect a lock file and report whether it appears active or stale without deleting it."""
    if not lock_path.exists():
        return {"exists": False, "stale": False, "reason": "not_locked"}
    raw, meta = _read_lock_record(lock_path)
    if raw is None:
        return {"exists": False, "stale": False, "reason": "not_locked"}
    if meta.get("unreadable"):
        return {"exists": True, "stale": False, "reason": "unreadable"}

    token = meta.get("token") if isinstance(meta.get("token"), str) else None
    pid = meta.get("pid") if isinstance(meta.get("pid"), int) and not isinstance(meta.get("pid"), bool) else None
    hostname = meta.get("hostname") if isinstance(meta.get("hostname"), str) else None
    created_at = (
        float(meta["created_at_epoch"])
        if isinstance(meta.get("created_at_epoch"), (int, float)) and not isinstance(meta.get("created_at_epoch"), bool)
        else None
    )

    try:
        stat_age = max(0.0, time.time() - lock_path.stat().st_mtime)
    except OSError:
        stat_age = 0.0
    age_s = max(0.0, time.time() - created_at) if created_at is not None else stat_age
    local_host = socket.gethostname()

    # Never use age alone to evict a lock created on an unverified remote host!
    if hostname is not None and hostname != local_host:
        return {
            "exists": True,
            "stale": False,
            "reason": "remote_host_unverified",
            "pid": pid,
            "hostname": hostname,
            "token": token,
            "age_seconds": round(age_s, 2),
        }

    if pid is not None:
        alive = _is_pid_alive(pid)
        if alive is False:
            return {
                "exists": True,
                "stale": True,
                "reason": "dead_pid",
                "pid": pid,
                "hostname": hostname,
                "token": token,
                "age_seconds": round(age_s, 2),
            }
        if alive is True:
            return {
                "exists": True,
                "stale": False,
                "reason": "active_pid",
                "pid": pid,
                "hostname": hostname,
                "token": token,
                "age_seconds": round(age_s, 2),
            }

    # Only reach here when PID is missing/indeterminate AND host is local or absent
    if meta.get("corrupt") and stale_after_seconds is not None and age_s >= stale_after_seconds:
        return {
            "exists": True,
            "stale": True,
            "reason": "corrupt_and_age_exceeded",
            "pid": pid,
            "hostname": hostname,
            "token": token,
            "age_seconds": round(age_s, 2),
        }

    return {
        "exists": True,
        "stale": False,
        "reason": "indeterminate_or_active",
        "pid": pid,
        "hostname": hostname,
        "token": token,
        "age_seconds": round(age_s, 2),
    }


@contextmanager
def _os_recovery_guard(guard_path: Path) -> Iterator[bool]:
    """Acquire a non-blocking cross-platform OS-level advisory lock for recovery.

    Because the OS kernel releases `msvcrt.locking` (Windows) and `fcntl.flock`
    (POSIX) automatically when the owning process exits or is killed, a crashed
    process can NEVER leave behind a permanently stale recovery guard.
    The guard file itself is intentionally never unlinked to avoid inode-split races.
    """
    guard_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(guard_path), os.O_CREAT | os.O_RDWR)
    acquired = False
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
            os.fsync(fd)
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                acquired = True
            except OSError:
                acquired = False
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except (BlockingIOError, OSError):
                acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def _try_recover_stale_lock(lock_path: Path, stale_after_seconds: float | None = None) -> bool:
    """Attempt OS-guarded, revalidated recovery of a confirmed-stale lock file."""
    guard_path = lock_path.parent / f".{lock_path.name}.recovery.guard"
    with _os_recovery_guard(guard_path) as acquired:
        if not acquired:
            return False
        try:
            raw_snap, meta_snap = _read_lock_record(lock_path)
            if raw_snap is None or meta_snap.get("unreadable"):
                return False
            diag = diagnose_lock(lock_path, stale_after_seconds=stale_after_seconds)
            if diag.get("stale") is not True:
                return False
            # Re-read immediately before quarantine to ensure lock was NOT replaced!
            raw_now, _ = _read_lock_record(lock_path)
            if raw_now != raw_snap:
                return False
            quarantine = lock_path.parent / f".{lock_path.name}.stale.{uuid.uuid4().hex}"
            os.replace(str(lock_path), str(quarantine))
            q_raw, _ = _read_lock_record(quarantine)
            if q_raw != raw_snap:
                # Unexpected swap: restore if slot is empty!
                try:
                    if not lock_path.exists():
                        os.replace(str(quarantine), str(lock_path))
                except OSError:
                    pass
                return False
            quarantine.unlink(missing_ok=True)
            return True
        except (FileNotFoundError, OSError):
            return False


@contextmanager
def file_lock(
    lock_path: Path,
    timeout_seconds: float = 30.0,
    poll_seconds: float = 0.05,
    *,
    recover_stale: bool = False,
    stale_after_seconds: float | None = None,
) -> Iterator[str]:
    """Cross-platform token-owned exclusive lock file using atomic O_CREAT|O_EXCL.

    Yields the unique ownership token for this acquisition. On exit, removes the
    lock file ONLY if its current owner token still matches.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    token = uuid.uuid4().hex
    owner_meta = {
        "token": token,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "created_at_epoch": time.time(),
    }

    while True:
        if _create_lock_file(lock_path, owner_meta):
            break
        if recover_stale:
            diag = diagnose_lock(lock_path, stale_after_seconds=stale_after_seconds)
            if diag.get("stale") is True:
                _try_recover_stale_lock(lock_path, stale_after_seconds=stale_after_seconds)
                continue
        if time.monotonic() >= deadline:
            diag = diagnose_lock(lock_path, stale_after_seconds=stale_after_seconds)
            raise TimeoutError(
                f"Could not acquire lock {lock_path} within {timeout_seconds}s "
                f"(status={diag.get('reason')}, pid={diag.get('pid')}, stale={diag.get('stale')})"
            )
        time.sleep(poll_seconds)

    try:
        yield token
    finally:
        _release_if_owner(lock_path, token)
