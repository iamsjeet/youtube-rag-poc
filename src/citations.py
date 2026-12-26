"""Strict citation registry and validation for grounded RAG answers.

Guarantees exact 1-to-1 chunk-level citation identity:
- Timestamp-unavailable chunks ALWAYS include `cid:<chunk_id>` in their canonical
  display citation: `[video_id | timestamp unavailable | cid:<chunk_id>]`.
- Timestamped chunks that collide on `(video_id, timestamp)` within a retrieval
  set are also disambiguated with `| cid:<chunk_id>`.
- Bare source-level citations (e.g. `[video_id | timestamp unavailable]` without
  a chunk ID) are recorded separately in `source_level_citations` and CANNOT
  silently satisfy or establish support for multiple chunks.
- Unknown chunk IDs, invented video IDs, combined brackets, and hidden
  `claims[].evidence_ids` absent from visible prose are caught strictly.
- `semantic_support_status` is always `'requires_human_review'` — structural
  traceability never implies factual entailment.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

ANY_BRACKET_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
TS_EXPR = r"(?:\d{1,2}:\d{2}(?::\d{2})?(?:[–\-]\d{1,2}:\d{2}(?::\d{2})?)?|timestamp unavailable)"

# Exact chunk-level citation with video_id + timestamp + chunk_id:
#   [video_id | timestamp unavailable | cid:<chunk_id>]
#   [video_id | 05:14–06:31 | cid:<chunk_id>]
VALID_VID_TS_CID_RE = re.compile(
    rf"^(?P<vid>[A-Za-z0-9_-]{{11}})\s*\|\s*(?P<ts>{TS_EXPR})\s*\|\s*cid:(?P<cid>[A-Za-z0-9_.\-]+)$"
)
# Timestamp-bearing display citation (exact chunk-level only when unique in registry):
VALID_SINGLE_REF_RE = re.compile(rf"^(?P<vid>[A-Za-z0-9_-]{{11}})\s*(?:\||@)\s*(?P<ts>{TS_EXPR})$")
# Bare internal exact chunk ID citation: [cid:<chunk_id>]
CID_REF_RE = re.compile(r"^cid:(?P<cid>[A-Za-z0-9_.\-]+)$")


def _timestamp_label(metadata: dict[str, Any]) -> str:
    point = (metadata.get("point_timestamp") or "").strip()
    start = (metadata.get("start_timestamp") or "").strip()
    end = (metadata.get("end_timestamp") or "").strip()
    if point and not (start and end):
        return point
    if start and end:
        return f"{start}–{end}"
    if start:
        return start
    return "timestamp unavailable"


def format_display_citation(metadata: dict[str, Any], chunk_id: str | None = None) -> str:
    """Format canonical citation from metadata (includes cid when timestamp unavailable)."""
    vid = (metadata.get("video_id") or "unknown").strip()
    ts_label = _timestamp_label(metadata)
    eff_cid = (chunk_id or metadata.get("chunk_id") or "").strip()
    if ts_label == "timestamp unavailable" and eff_cid:
        return f"[{vid} | timestamp unavailable | cid:{eff_cid}]"
    return f"[{vid} | {ts_label}]"


def build_citation_registry(retrieved_chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build strict 1-to-1 allowed-citation registry keyed by chunk_id."""
    raw_entries: list[tuple[str, dict[str, Any], str, str]] = []
    for item in retrieved_chunks:
        cid = str(item.get("chunk_id") or "").strip()
        if not cid:
            continue
        meta = item.get("metadata") or {}
        vid = str(meta.get("video_id") or "").strip()
        ts_label = _timestamp_label(meta)
        raw_entries.append((cid, meta, vid, ts_label))

    # Detect any colliding (video_id, ts_label) pairs across timestamped chunks
    pair_counts = Counter((vid, ts_label) for _, _, vid, ts_label in raw_entries)

    registry: dict[str, dict[str, Any]] = {}
    for cid, meta, vid, ts_label in raw_entries:
        requires_cid = (ts_label == "timestamp unavailable") or (pair_counts[(vid, ts_label)] > 1)
        if requires_cid:
            display = f"[{vid} | {ts_label} | cid:{cid}]"
            legacy_display = ""  # Do NOT accept bare ambiguous legacy form as exact match!
            citation_granularity = "exact_chunk_id_required"
        else:
            display = f"[{vid} | {ts_label}]"
            legacy_display = f"[{vid} @ {ts_label}]"
            citation_granularity = "unique_timestamp_chunk"

        registry[cid] = {
            "chunk_id": cid,
            "video_id": vid,
            "point_timestamp": str(meta.get("point_timestamp") or "").strip(),
            "start_timestamp": str(meta.get("start_timestamp") or "").strip(),
            "end_timestamp": str(meta.get("end_timestamp") or "").strip(),
            "timestamp_label": ts_label,
            "requires_chunk_id": requires_cid,
            "citation_granularity": citation_granularity,
            "display": display,
            "legacy_display": legacy_display,
            "chunk_type": meta.get("chunk_type") or "unknown",
            "verification_status": meta.get("verification_status") or "unverified",
        }
    return registry


def _looks_like_citation_attempt(inner: str) -> bool:
    """Return True if a bracketed snippet looks like a source citation attempt."""
    s = inner.strip()
    if s.startswith("cid:") or "| cid:" in s:
        return True
    if ("@" in s or "|" in s) and re.search(r"[A-Za-z0-9_-]{8,}", s):
        return True
    if "," in s and ("@" in s or "|" in s):
        return True
    if "timestamp unavailable" in s.lower():
        return True
    return False


def validate_answer_citations(
    answer_text: str,
    registry: dict[str, dict[str, Any]],
    claims: list[dict[str, Any]] | None = None,
    *,
    require_claims_for_factual: bool = False,
    evidence_status: str | None = None,
) -> dict[str, Any]:
    """Validate visible inline citations, source-level ambiguity, and claims strictly."""
    # Exact 1-to-1 maps (each display maps to EXACTLY ONE chunk_id!)
    exact_displays: dict[str, str] = {}
    exact_legacy: dict[str, str] = {}
    vid_ts_to_cids: dict[tuple[str, str], list[str]] = {}
    known_vids: set[str] = set()

    for cid, entry in registry.items():
        exact_displays[entry["display"]] = cid
        if entry["legacy_display"]:
            exact_legacy[entry["legacy_display"]] = cid
        vid_ts_to_cids.setdefault((entry["video_id"], entry["timestamp_label"]), []).append(cid)
        known_vids.add(entry["video_id"])

    valid_visible_citations: list[dict[str, str]] = []
    source_level_citations: list[dict[str, str]] = []
    invalid_citations: list[dict[str, str]] = []
    syntax_valid_count = 0
    syntax_attempt_count = 0
    visibly_cited_chunk_ids: set[str] = set()

    # 1. Validate visible inline bracket citations in answer_text ONLY
    for match in ANY_BRACKET_CITATION_RE.finditer(answer_text or ""):
        raw_bracket = match.group(0)
        inner = match.group(1).strip()
        if not _looks_like_citation_attempt(inner):
            continue

        syntax_attempt_count += 1
        if "," in inner or ";" in inner:
            invalid_citations.append({"raw": raw_bracket, "reason": "combined_multiple_citations_in_one_bracket"})
            continue

        # A. [cid:<chunk_id>]
        cid_match = CID_REF_RE.match(inner)
        if cid_match:
            syntax_valid_count += 1
            cid = cid_match.group("cid")
            if cid in registry:
                valid_visible_citations.append(
                    {
                        "raw": raw_bracket,
                        "chunk_id": cid,
                        "display": registry[cid]["display"],
                        "granularity": "chunk_level",
                    }
                )
                visibly_cited_chunk_ids.add(cid)
            else:
                invalid_citations.append({"raw": raw_bracket, "reason": "unretrieved_or_unknown_chunk_id"})
            continue

        # B. [video_id | <ts or timestamp unavailable> | cid:<chunk_id>]
        full_match = VALID_VID_TS_CID_RE.match(inner)
        if full_match:
            syntax_valid_count += 1
            vid = full_match.group("vid")
            ts_norm = full_match.group("ts").replace("-", "–")
            cid = full_match.group("cid")
            if cid not in registry:
                invalid_citations.append({"raw": raw_bracket, "reason": "unretrieved_or_unknown_chunk_id"})
                continue
            entry = registry[cid]
            if entry["video_id"] != vid:
                invalid_citations.append({"raw": raw_bracket, "reason": "chunk_id_video_id_mismatch"})
                continue
            if entry["timestamp_label"] != ts_norm:
                invalid_citations.append({"raw": raw_bracket, "reason": "chunk_id_timestamp_mismatch"})
                continue
            valid_visible_citations.append(
                {
                    "raw": raw_bracket,
                    "chunk_id": cid,
                    "display": entry["display"],
                    "granularity": "chunk_level",
                }
            )
            visibly_cited_chunk_ids.add(cid)
            continue

        # C. [video_id | <ts or timestamp unavailable>] (no cid)
        fmt_match = VALID_SINGLE_REF_RE.match(inner)
        if not fmt_match:
            invalid_citations.append({"raw": raw_bracket, "reason": "malformed_citation_syntax"})
            continue

        syntax_valid_count += 1
        vid = fmt_match.group("vid")
        ts_norm = fmt_match.group("ts").replace("-", "–")
        if raw_bracket in exact_displays:
            cid = exact_displays[raw_bracket]
            valid_visible_citations.append(
                {
                    "raw": raw_bracket,
                    "chunk_id": cid,
                    "display": raw_bracket,
                    "granularity": "chunk_level",
                }
            )
            visibly_cited_chunk_ids.add(cid)
        elif raw_bracket in exact_legacy:
            cid = exact_legacy[raw_bracket]
            valid_visible_citations.append(
                {
                    "raw": raw_bracket,
                    "chunk_id": cid,
                    "display": registry[cid]["display"],
                    "granularity": "chunk_level",
                }
            )
            visibly_cited_chunk_ids.add(cid)
        elif (vid, ts_norm) in vid_ts_to_cids:
            # Ambiguous or untimestamped bare reference -> source-level only, NOT chunk-level!
            matching_cids = vid_ts_to_cids[(vid, ts_norm)]
            reason = (
                "ambiguous_source_level_citation_multiple_chunks"
                if len(matching_cids) > 1
                else "source_level_missing_exact_chunk_id"
            )
            source_level_citations.append(
                {
                    "raw": raw_bracket,
                    "video_id": vid,
                    "timestamp": ts_norm,
                    "granularity": "source_level",
                    "candidate_chunk_count": str(len(matching_cids)),
                    "reason": reason,
                }
            )
            invalid_citations.append({"raw": raw_bracket, "reason": reason})
        elif vid not in known_vids:
            invalid_citations.append({"raw": raw_bracket, "reason": "invented_or_unretrieved_video_id"})
        else:
            invalid_citations.append({"raw": raw_bracket, "reason": "timestamp_not_in_retrieved_registry"})

    # 2. Validate structured claims SEPARATELY (never added into valid_visible_citations!)
    missing_claim_evidence: list[str] = []
    invalid_claim_evidence_ids: list[dict[str, str]] = []
    unshown_claim_evidence_ids: list[str] = []
    total_claims = 0
    covered_claims = 0

    if claims:
        for idx, cl in enumerate(claims, start=1):
            total_claims += 1
            if not isinstance(cl, dict):
                missing_claim_evidence.append(f"claim_{idx}: malformed_claim_object")
                continue
            ct = cl.get("claim_text")
            if not isinstance(ct, str) or not ct.strip():
                missing_claim_evidence.append(f"claim_{idx}: missing_or_empty_claim_text")
                continue
            raw_eids = cl.get("evidence_ids")
            if not isinstance(raw_eids, list):
                missing_claim_evidence.append(f"claim_{idx}: invalid_evidence_ids_type")
                continue
            ev_ids = [str(e).strip() for e in raw_eids if isinstance(e, str) and str(e).strip()]
            if not ev_ids:
                missing_claim_evidence.append(f"claim_{idx}: {ct.strip()[:80]}")
                continue

            claim_ok = True
            for eid in ev_ids:
                if eid not in registry:
                    claim_ok = False
                    invalid_claim_evidence_ids.append(
                        {
                            "claim_index": str(idx),
                            "evidence_id": eid,
                            "reason": "claim_references_unretrieved_chunk_id",
                        }
                    )
                elif eid not in visibly_cited_chunk_ids:
                    unshown_claim_evidence_ids.append(eid)
            if claim_ok:
                covered_claims += 1

    factual_missing_claims = (
        require_claims_for_factual
        and (evidence_status or "").lower() in {"supported", "partial", "conflicting_evidence"}
        and total_claims == 0
    )
    if factual_missing_claims:
        missing_claim_evidence.append("factual_response_missing_claims_array")

    unshown_unique = sorted(set(unshown_claim_evidence_ids))
    syntax_validity = round(syntax_valid_count / syntax_attempt_count, 4) if syntax_attempt_count > 0 else 0.0
    total_visible_checked = len(valid_visible_citations) + len(invalid_citations)
    ref_validity = round(len(valid_visible_citations) / total_visible_checked, 4) if total_visible_checked > 0 else 0.0
    if total_claims > 0:
        claim_coverage = round(covered_claims / total_claims, 4)
    elif factual_missing_claims:
        claim_coverage = 0.0
    else:
        claim_coverage = 1.0 if valid_visible_citations else 0.0

    fully_traceable = bool(
        len(valid_visible_citations) > 0
        and len(invalid_citations) == 0
        and len(missing_claim_evidence) == 0
        and len(invalid_claim_evidence_ids) == 0
        and len(unshown_unique) == 0
    )

    return {
        "valid_visible_citations": valid_visible_citations,
        "exact_chunk_citations": valid_visible_citations,
        "source_level_citations": source_level_citations,
        "invalid_citations": invalid_citations,
        "missing_claim_evidence": missing_claim_evidence,
        "invalid_claim_evidence_ids": invalid_claim_evidence_ids,
        "unshown_claim_evidence_ids": unshown_unique,
        "citation_syntax_validity": syntax_validity,
        "citation_reference_validity": ref_validity,
        "claim_evidence_coverage": claim_coverage,
        "fully_traceable": fully_traceable,
        "semantic_support_status": "requires_human_review",
        # Backward-compatible aliases (strictly exact visible chunk-level only!)
        "valid_citations": valid_visible_citations,
        "missing_citations": missing_claim_evidence,
        "citation_precision": ref_validity,
        "citation_coverage": claim_coverage,
    }
