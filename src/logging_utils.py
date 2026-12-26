"""Structured standard logging with run/request IDs and secret redaction."""

from __future__ import annotations

import logging
import re
import traceback
import uuid
from typing import Any

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{16,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{12,}", re.I),
    re.compile(r"(GEMINI_API_KEY\s*=\s*)\S+", re.I),
    re.compile(r"(OPENAI_API_KEY\s*=\s*)\S+", re.I),
    re.compile(r"(GOOGLE_API_KEY\s*=\s*)\S+", re.I),
    re.compile(r"""(["']?(?:x-goog-api-key|api[-_]?key)["']?\s*[:=]\s*["']?)[^"'\s,}]+""", re.I),
    re.compile(r"([?&]key=)[^&\s\"']+", re.I),
)


def sanitize_message(text: str) -> str:
    """Redact potential credentials or API keys from logs and error text."""
    out = str(text or "")
    for pat in _SECRET_PATTERNS:
        if pat.groups:
            out = pat.sub(r"\1<REDACTED>", out)
        else:
            out = pat.sub("<REDACTED>", out)
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips credential-shaped tokens from every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = sanitize_message(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(sanitize_message(a) if isinstance(a, str) else a for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: (sanitize_message(v) if isinstance(v, str) else v) for k, v in record.args.items()}
        if record.exc_info:
            exc_formatted = "".join(traceback.format_exception(*record.exc_info))
            record.exc_text = sanitize_message(exc_formatted).rstrip()
            record.exc_info = None
        elif isinstance(record.exc_text, str):
            record.exc_text = sanitize_message(record.exc_text)
        return True


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured stdlib logger with secret redaction enabled."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, str(level or "INFO").upper(), logging.INFO)
    logger.setLevel(numeric_level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    run_id: str | None = None,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a compact, secret-safe key=value structured log event."""
    parts = [f"event={event}"]
    if run_id:
        parts.append(f"run_id={run_id}")
    for key, val in fields.items():
        if val is None:
            continue
        safe_val = sanitize_message(str(val))
        if len(safe_val) > 200:
            safe_val = safe_val[:197] + "..."
        parts.append(f"{key}={safe_val}")
    logger.log(level, " ".join(parts))
