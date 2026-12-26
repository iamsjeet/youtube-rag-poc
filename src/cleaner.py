"""Conservative text cleaner for YouTube Travel RAG POC.

Preserves Hindi Devanagari, English, Hinglish, rupee amounts, names, numbers,
timestamps, and units verbatim. Performs whitespace normalization and safe
formatting cleanup only — never translates, transliterates, or paraphrases.
"""

from __future__ import annotations

import re

_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def clean_text(text: str | None) -> str:
    """Conservatively normalize whitespace and zero-width artifacts only."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines).strip()
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned


def clean_inline(text: str | None) -> str:
    """Normalize a single-line field without altering meaning or script."""
    cleaned = clean_text(text)
    return _MULTISPACE_RE.sub(" ", cleaned.replace("\n", " ")).strip()
