"""Evidence validation stage for Tripzy YouTube Travel Intelligence POC.

Validates POI candidates and destination candidates against saved transcripts
and frame annotations WITHOUT modifying the original analysis outputs.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
TIME_RE = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})$")

# Generic / unqualified venue labels that should never be auto-verified as exact POIs
GENERIC_POI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^bollywood studios$", re.I),
    re.compile(r"^ganges river cremation ghats$", re.I),
    re.compile(r"^(?:local|unnamed|unknown)\s+", re.I),
)


def parse_timestamp_seconds(ts: str | None) -> int | None:
    """Parse MM:SS or HH:MM:SS into integer seconds."""
    if not ts or not isinstance(ts, str):
        return None
    m = TIME_RE.match(ts.strip())
    if not m:
        return None
    hours = int(m.group(1) or 0)
    minutes = int(m.group(2))
    seconds = int(m.group(3))
    return hours * 3600 + minutes * 60 + seconds


def normalize_modality(raw_type: str | None, excerpt: str | None) -> str:
    """Normalize evidence modality into audio, on_screen_text, or visual_inference."""
    t = (raw_type or "").strip().lower()
    ex = (excerpt or "").lower()
    if t == "audio":
        return "audio"
    if "on-screen" in ex or "label" in ex or "title card" in ex or t == "on_screen_text":
        return "on_screen_text"
    return "visual_inference"


def infer_name_source(modality: str) -> str:
    if modality == "audio":
        return "spoken"
    if modality == "on_screen_text":
        return "written_on_screen"
    return "visually_inferred"


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
        if tok
        not in {
            "the",
            "and",
            "for",
            "with",
            "that",
            "this",
            "from",
            "into",
            "about",
            "creator",
            "host",
            "narrator",
            "mentions",
            "describes",
            "visits",
            "attends",
        }
    }


def check_audio_evidence_against_transcript(
    poi_name: str,
    evidence_ts: str | None,
    excerpt: str,
    transcript_segments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check whether audio-evidenced POI actually appears in the saved transcript."""
    full_transcript = " ".join((s.get("text") or "") for s in transcript_segments)
    full_lower = full_transcript.lower()
    poi_lower = poi_name.strip().lower()
    has_devanagari_transcript = bool(DEVANAGARI_RE.search(full_transcript))

    exact_name_in_transcript = bool(poi_lower and poi_lower in full_lower)

    # Check if the evidence timestamp falls inside a transcript segment
    ev_sec = parse_timestamp_seconds(evidence_ts)
    matching_segment = None
    for seg in transcript_segments:
        s_sec = parse_timestamp_seconds(seg.get("start_timestamp"))
        e_sec = parse_timestamp_seconds(seg.get("end_timestamp"))
        if ev_sec is not None and s_sec is not None and e_sec is not None:
            if s_sec <= ev_sec <= e_sec:
                matching_segment = seg
                break

    seg_text = (matching_segment.get("text") or "").lower() if matching_segment else ""
    seg_tokens = _tokenize(seg_text)
    excerpt_tokens = _tokenize(excerpt)
    overlap = sorted(seg_tokens & excerpt_tokens)
    overlap_ratio = round(len(overlap) / max(1, len(excerpt_tokens)), 2) if excerpt_tokens else 0.0

    # Cross-script check: Latin POI name cited against Devanagari transcript cannot be
    # auto-rejected OR auto-verified purely by Latin string matching.
    cross_script = (
        has_devanagari_transcript and not exact_name_in_transcript and not re.search(r"[\u0900-\u097F]", poi_name)
    )

    if exact_name_in_transcript and (matching_segment is None or overlap_ratio >= 0.2 or poi_lower in seg_text):
        match_status = "matched_in_transcript"
    elif cross_script and matching_segment is not None:
        match_status = "needs_cross_script_review"
    elif matching_segment is not None and overlap_ratio >= 0.35:
        match_status = "partial_phrase_match"
    else:
        match_status = "not_found_in_transcript"

    return {
        "exact_name_in_transcript": exact_name_in_transcript,
        "timestamp_within_segment": matching_segment is not None,
        "segment_range": (
            f"{matching_segment.get('start_timestamp')}-{matching_segment.get('end_timestamp')}"
            if matching_segment
            else None
        ),
        "token_overlap_ratio": overlap_ratio,
        "cross_script_check_needed": cross_script,
        "match_status": match_status,
    }


def validate_analysis(analysis: dict[str, Any]) -> dict[str, Any]:
    """Validate POI candidates and destination candidates in one video's analysis JSON."""
    video_id = analysis.get("video_id", "unknown")
    transcript_segments = analysis.get("transcript") or []
    full_transcript = " ".join((s.get("text") or "") for s in transcript_segments)
    full_lower = full_transcript.lower()
    has_devanagari = bool(DEVANAGARI_RE.search(full_transcript))

    validated_pois: list[dict[str, Any]] = []
    for poi in analysis.get("poi_candidates") or []:
        name = str(poi.get("name") or "").strip()
        is_generic = any(p.match(name) for p in GENERIC_POI_PATTERNS)
        ev_items = poi.get("evidence") or []
        checked_evidence: list[dict[str, Any]] = []
        flags: list[str] = []

        if not ev_items:
            flags.append("missing_evidence")
        if is_generic:
            flags.append("generic_or_unqualified_poi_name")

        for ev in ev_items:
            excerpt = str(ev.get("excerpt_or_description") or "").strip()
            ts = ev.get("timestamp")
            modality = normalize_modality(ev.get("evidence_type"), excerpt)
            name_source = infer_name_source(modality)
            item_result: dict[str, Any] = {
                "timestamp": ts,
                "modality": modality,
                "name_source": name_source,
                "excerpt_or_description": excerpt,
            }
            if not excerpt:
                flags.append("empty_evidence_excerpt")
            if modality == "audio":
                tr_check = check_audio_evidence_against_transcript(name, ts, excerpt, transcript_segments)
                item_result["transcript_check"] = tr_check
                if tr_check["match_status"] == "not_found_in_transcript":
                    flags.append("audio_evidence_not_found_in_transcript")
                elif tr_check["match_status"] == "needs_cross_script_review":
                    flags.append("audio_evidence_cross_script_review")
                elif tr_check["match_status"] == "partial_phrase_match":
                    flags.append("audio_evidence_paraphrased_not_verbatim")
            else:
                flags.append("visual_only_requires_verification")

            checked_evidence.append(item_result)

        # Strict rule: never auto-verify if any flag is raised
        if any(
            f in flags
            for f in ("missing_evidence", "audio_evidence_not_found_in_transcript", "generic_or_unqualified_poi_name")
        ):
            verification_status = "needs_review"
        elif any(
            f in flags
            for f in (
                "audio_evidence_cross_script_review",
                "visual_only_requires_verification",
                "audio_evidence_paraphrased_not_verbatim",
            )
        ):
            verification_status = "pending_human_verification"
        else:
            verification_status = "evidence_matched_unverified"

        validated_pois.append(
            {
                "name": name,
                "location": poi.get("location"),
                "category": poi.get("category"),
                "evidence_checked": checked_evidence,
                "flags": sorted(set(flags)),
                "verification_status": verification_status,
            }
        )

    # Keep destination_candidates strictly separate from confirmed POIs
    validated_destinations: list[dict[str, Any]] = []
    for dest in analysis.get("destination_candidates") or []:
        dname = str(dest).strip()
        in_transcript = dname.lower() in full_lower
        validated_destinations.append(
            {
                "name": dname,
                "mentioned_in_latin_transcript": in_transcript,
                "cross_script_check_needed": has_devanagari and not in_transcript,
                "visit_confirmed": False,
                "verification_status": (
                    "mentioned_in_transcript_pending_visit_check"
                    if in_transcript
                    else ("pending_cross_script_review" if has_devanagari else "not_found_in_transcript_needs_review")
                ),
            }
        )

    return {
        "video_id": video_id,
        "poi_count": len(validated_pois),
        "pois_needing_review": sum(1 for p in validated_pois if p["verification_status"] == "needs_review"),
        "destination_candidates_count": len(validated_destinations),
        "destinations_not_in_latin_transcript": sum(
            1
            for d in validated_destinations
            if not d["mentioned_in_latin_transcript"] and not d["cross_script_check_needed"]
        ),
        "poi_validation": validated_pois,
        "destination_validation": validated_destinations,
    }


def validate_all_saved_analyses(base_dir: Path) -> dict[str, Any]:
    """Validate every *_analysis.json under transcripts/gemini/ and write reports/evidence_validation.json."""
    gem_dir = base_dir / "transcripts" / "gemini"
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    videos_report: list[dict[str, Any]] = []
    for path in sorted(gem_dir.glob("*_analysis.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        videos_report.append(validate_analysis(data))

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "validated_video_count": len(videos_report),
        "videos": videos_report,
    }
    out_path = reports_dir / "evidence_validation.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    report = validate_all_saved_analyses(root)
    print(f"Validated {report['validated_video_count']} saved analysis file(s) -> reports/evidence_validation.json")
