"""Canonical PreparedDocument adapters for Gemini JSON, local captions, and MarkItDown Markdown.

Supports two distinct source paths feeding the same downstream chunker:
- Source Path A: Gemini video-analysis JSON (`gemini_video_analysis`)
- Source Path B: Authorized local caption files (`.srt`, `.vtt`, `.txt`) and
  genuine MarkItDown-produced transcript Markdown (`markitdown_markdown`).

Fixes evidence granularity so point-in-time frame annotations, individual POI
observations, practical tips, summaries, uncertainties, and continuous
transcript passages each remain independently addressable with exact timestamps
and provenance. Never misclassifies visual evidence as spoken evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.cleaner import clean_inline, clean_text
from src.config import DOCUMENT_SCHEMA_VERSION

SRT_TIME_RE = re.compile(
    r"^(?P<sh>\d{1,2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{3})\s*-->\s*"
    r"(?P<eh>\d{1,2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{3})"
)
VTT_SHORT_TIME_RE = re.compile(
    r"^(?P<sm>\d{2}):(?P<ss>\d{2})\.(?P<sms>\d{3})\s*-->\s*"
    r"(?P<em>\d{2}):(?P<es>\d{2})\.(?P<ems>\d{3})"
)
TXT_EXPLICIT_RANGE_RE = re.compile(
    r"^\[?(?P<start>\d{1,2}:\d{2}(?::\d{2})?)\s*(?:-|–|—|to)\s*(?P<end>\d{1,2}:\d{2}(?::\d{2})?)\]?\s*[:\-]?\s*(?P<text>.+)$",
    re.I,
)
TXT_EXPLICIT_POINT_RE = re.compile(r"^\[(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\]\s*[:\-]?\s*(?P<text>.+)$")
BLOCKED_REPORT_MARKERS = (
    "blocked_authorization_required",
    "no transcript content was retrieved",
    "automated retrieval attempted:** `false`",
    "place creator-provided or appropriately licensed caption files",
)


@dataclass
class PreparedSection:
    section_id: str
    chunk_type: (
        str  # transcript_segment | travel_summary | poi_evidence | practical_tip | frame_annotation | uncertainty
    )
    source_type: (
        str  # gemini_video_analysis | local_caption_srt | local_caption_vtt | local_caption_txt | markitdown_markdown
    )
    text: str  # processed_text (cleaned conservatively)
    language: str
    start_timestamp: str | None = None
    end_timestamp: str | None = None
    point_timestamp: str | None = None
    timestamp_available: bool = False
    original_timestamp_raw: str | None = None
    source_segment_ids: list[str] = field(default_factory=list)
    verification_status: str = "ai_generated_unverified"
    caption_origin: str = "unknown"  # manual | automatic | ai_generated | unknown
    track_type: str = "unknown"  # original | translated | unknown
    evidence_modality: str = (
        "unknown"  # spoken | caption | visual_frame | on_screen_graphic | ai_inferred | unverified_candidate | summary
    )
    is_visual_evidence: bool = False
    is_transcript_evidence: bool = False
    original_text: str = ""
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedDocument:
    video_id: str
    video_url: str
    title: str
    channel_name: str
    primary_language: str
    source_type: str
    source_file: str
    source_id: str = ""
    caption_origin: str = "unknown"
    track_type: str = "unknown"
    is_translation: bool | None = None
    processing_status: str = "ready"  # ready | empty | invalid | unavailable_status_report
    error_reason: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    sections: list[PreparedSection] = field(default_factory=list)
    markdown_text: str = ""
    document_schema_version: str = DOCUMENT_SCHEMA_VERSION


def _stable_source_id(video_id: str, source_type: str, filename: str) -> str:
    slug = hashlib.sha256(f"{video_id}:{source_type}:{filename}".encode("utf-8")).hexdigest()[:10]
    return f"{video_id}__{source_type}__{slug}"


def _format_ts_from_hms(h: int, m: int, s: int) -> str:
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _normalize_caption_meta_from_filename(filename: str) -> tuple[str, str, str, bool | None]:
    """Conservatively infer (language, caption_origin, track_type, is_translation) from filename tokens.

    Never assumes an unlabeled file is original or manual.
    """
    stem = Path(filename).stem.lower()
    dot_parts = [p for p in re.split(r"[._\s]+", stem) if p]
    tokens = set(re.split(r"[._\-\s]+", stem))

    lang = "unknown"
    for cand in ("hi-orig", "en-orig", "en-in", "en-us", "en-gb"):
        if cand in dot_parts:
            lang = cand
            break
    if lang == "unknown":
        for cand in ("hi", "en", "de", "fr", "es"):
            if cand in tokens:
                lang = cand
                break

    if "manual" in tokens or "human" in tokens or "creator" in tokens:
        origin = "manual"
    elif "auto" in tokens or "asr" in tokens or "generated" in tokens:
        origin = "automatic"
    else:
        origin = "unknown"

    if "translated" in tokens or "translation" in tokens or "trans" in tokens:
        track_type = "translated"
        is_translation: bool | None = True
    elif "orig" in tokens or "original" in tokens or "hi-orig" in stem or "en-orig" in stem:
        track_type = "original"
        is_translation = False
    else:
        track_type = "unknown"
        is_translation = None

    return lang, origin, track_type, is_translation


def load_channel_map(metadata_csv: Path) -> dict[str, dict[str, str]]:
    """Read channel names, titles, and canonical URLs from metadata/videos.csv."""
    if not metadata_csv.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with metadata_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vid = row.get("video_id", "").strip()
            if vid:
                out[vid] = {
                    "channel_name": row.get("channel_name", "").strip(),
                    "title": row.get("title", "").strip(),
                    "canonical_url": row.get("canonical_url", "").strip(),
                    "duration_hms": row.get("duration_hms", "").strip(),
                    "declared_audio_language": row.get("declared_audio_language", "").strip(),
                }
    return out


def _load_validation_map(validation_path: Path | None) -> dict[str, dict[str, Any]]:
    if not validation_path or not validation_path.exists():
        return {}
    payload = json.loads(validation_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for vid_entry in payload.get("videos") or []:
        vid = vid_entry.get("video_id")
        if vid:
            out[vid] = {
                "pois": {p["name"]: p for p in (vid_entry.get("poi_validation") or []) if p.get("name")},
                "destinations": {
                    d["name"]: d for d in (vid_entry.get("destination_validation") or []) if d.get("name")
                },
            }
    return out


def adapt_gemini_analysis_json(
    analysis_path: Path,
    channel_info: dict[str, str] | None = None,
    validation_info: dict[str, Any] | None = None,
) -> PreparedDocument:
    """Adapt one Gemini *_analysis.json with fine-grained, independently addressable evidence."""
    data = json.loads(analysis_path.read_text(encoding="utf-8"))
    video_id = str(data.get("video_id") or "").strip()
    if not video_id:
        raise ValueError(f"Missing required field 'video_id' in {analysis_path}")

    ch_info = channel_info or {}
    val_info = validation_info or {"pois": {}, "destinations": {}}
    video_url = clean_inline(
        data.get("video_url") or ch_info.get("canonical_url") or f"https://www.youtube.com/watch?v={video_id}"
    )
    title = clean_inline(data.get("video_title") or ch_info.get("title") or video_id)
    channel_name = clean_inline(ch_info.get("channel_name") or "")
    primary_lang = clean_inline(data.get("primary_language") or "unknown")
    model_name = clean_inline((data.get("processing_metadata") or {}).get("model") or "gemini-helium")
    rel_source = analysis_path.name
    source_type = "gemini_video_analysis"
    source_id = _stable_source_id(video_id, source_type, rel_source)

    sections: list[PreparedSection] = []
    md_lines: list[str] = [
        f"# {title}",
        "",
        "> **Provenance Notice:** This Markdown document was adapted from a **Gemini-generated video-analysis JSON**",
        f"> (`{rel_source}`, model `{model_name}`). It is **NOT** a MarkItDown-converted caption file and is",
        "> **NOT** an independently verified verbatim transcript.",
        "",
        f"- **Video ID:** `{video_id}`",
        f"- **Source ID:** `{source_id}`",
        f"- **Video URL:** {video_url}",
        f"- **Channel:** {channel_name or 'unknown'}",
        f"- **Primary Language:** `{primary_lang}`",
        f"- **Source Type:** `{source_type}`",
        "",
        "## 1. AI-Generated Transcript Passages",
        "",
    ]

    # 1. Transcript passages (continuous start-end ranges; spoken evidence)
    for idx, seg in enumerate(data.get("transcript") or [], start=1):
        if not isinstance(seg, dict):
            continue
        orig_text = str(seg.get("text") or "")
        proc_text = clean_text(orig_text)
        if not proc_text:
            continue
        start_ts = clean_inline(seg.get("start_timestamp")) or None
        end_ts = clean_inline(seg.get("end_timestamp")) or None
        raw_ts = f"{start_ts}-{end_ts}" if (start_ts or end_ts) else None
        seg_lang = clean_inline(seg.get("language") or primary_lang)
        seg_id = f"{video_id}_tr_{idx:03d}"

        sections.append(
            PreparedSection(
                section_id=seg_id,
                chunk_type="transcript_segment",
                source_type=source_type,
                text=proc_text,
                original_text=orig_text,
                language=seg_lang,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                point_timestamp=None,
                timestamp_available=bool(start_ts or end_ts),
                original_timestamp_raw=raw_ts,
                source_segment_ids=[seg_id],
                verification_status="ai_generated_transcript_unverified",
                caption_origin="ai_generated",
                track_type="original",
                evidence_modality="spoken",
                is_visual_evidence=False,
                is_transcript_evidence=True,
            )
        )
        ts_label = f"{start_ts or 'unavailable'}–{end_ts or 'unavailable'}"
        md_lines.extend([f"### Passage `{seg_id}` [{ts_label}] (`{seg_lang}`)", "", proc_text, ""])

    # 2. Travel summary (NO invented timestamp range!)
    ts_obj = data.get("travel_summary") or {}
    summary_parts: list[str] = []
    if isinstance(ts_obj, dict):
        if ts_obj.get("overview"):
            summary_parts.append(f"Overview: {clean_text(ts_obj['overview'])}")
        for key, label in (
            ("destinations", "Destinations mentioned/shown"),
            ("pois_and_attractions", "POIs and attractions"),
            ("travel_routes", "Travel routes"),
            ("activities", "Activities and experiences"),
            ("accommodations", "Accommodations"),
            ("food_recommendations", "Food recommendations"),
            ("transport_info", "Transport info"),
            ("explicit_costs", "Explicit costs mentioned"),
            ("travel_durations", "Travel durations"),
            ("best_season_and_weather", "Best season and weather"),
            ("practical_tips_and_warnings", "Practical tips and warnings"),
        ):
            vals = ts_obj.get(key)
            if isinstance(vals, list) and vals:
                items = [clean_inline(str(v)) for v in vals if clean_inline(str(v))]
                if items:
                    summary_parts.append(f"{label}: " + "; ".join(items))

    dest_candidates = [clean_inline(str(d)) for d in (data.get("destination_candidates") or []) if clean_inline(str(d))]
    if dest_candidates:
        dest_notes = [
            f"{d} [{val_info['destinations'].get(d, {}).get('verification_status', 'unverified_candidate')}]"
            for d in dest_candidates
        ]
        summary_parts.append("Destination candidates (visit not auto-confirmed): " + "; ".join(dest_notes))

    if summary_parts:
        summary_text = "\n".join(summary_parts)
        summary_id = f"{video_id}_summary_001"
        sections.append(
            PreparedSection(
                section_id=summary_id,
                chunk_type="travel_summary",
                source_type=source_type,
                text=summary_text,
                original_text=summary_text,
                language="en",
                start_timestamp=None,
                end_timestamp=None,
                point_timestamp=None,
                timestamp_available=False,
                original_timestamp_raw=None,
                source_segment_ids=[summary_id],
                verification_status="ai_summary_unverified",
                caption_origin="ai_generated",
                track_type="unknown",
                evidence_modality="summary",
                is_visual_evidence=False,
                is_transcript_evidence=False,
            )
        )
        md_lines.extend(
            ["## 2. Travel Summary & Logistics (AI-Generated Summary, Not Verbatim Speech)", "", summary_text, ""]
        )

    # 3. Practical tips (distinct evidence type, no invented timestamps!)
    top_tips = [clean_inline(str(t)) for t in (data.get("practical_tips") or []) if clean_inline(str(t))]
    if top_tips:
        md_lines.extend(["## 3. Practical Tips", ""])
        for idx, tip in enumerate(top_tips, start=1):
            tip_id = f"{video_id}_tip_{idx:03d}"
            sections.append(
                PreparedSection(
                    section_id=tip_id,
                    chunk_type="practical_tip",
                    source_type=source_type,
                    text=f"Practical tip: {tip}",
                    original_text=tip,
                    language="en",
                    start_timestamp=None,
                    end_timestamp=None,
                    point_timestamp=None,
                    timestamp_available=False,
                    original_timestamp_raw=None,
                    source_segment_ids=[tip_id],
                    verification_status="ai_extracted_unverified",
                    caption_origin="ai_generated",
                    track_type="unknown",
                    evidence_modality="ai_inferred",
                    is_visual_evidence=False,
                    is_transcript_evidence=False,
                )
            )
            md_lines.append(f"- `{tip_id}` [timestamp unavailable]: {tip}")
        md_lines.append("")

    # 4. Individual POI candidates (each POI & observation keeps its OWN identity and timestamp!)
    poi_md_lines: list[str] = []
    for idx, poi in enumerate(data.get("poi_candidates") or [], start=1):
        if not isinstance(poi, dict):
            continue
        pname = clean_inline(poi.get("name"))
        if not pname:
            continue
        pv = val_info["pois"].get(pname, {})
        v_status = pv.get("verification_status") or clean_inline(poi.get("verification_status") or "pending")
        flags = pv.get("flags") or []
        loc = clean_inline(poi.get("location") or "unspecified")
        cat = clean_inline(poi.get("category") or "unspecified")
        cost = clean_inline(poi.get("cost"))
        acts = ", ".join(clean_inline(str(a)) for a in (poi.get("activities") or []) if clean_inline(str(a)))
        tips = "; ".join(clean_inline(str(t)) for t in (poi.get("travel_tips") or []) if clean_inline(str(t)))
        ev_items = [e for e in (poi.get("evidence") or []) if isinstance(e, dict)]

        if not ev_items:
            ev_items = [{"timestamp": None, "evidence_type": "unverified_candidate", "excerpt_or_description": ""}]

        for ev_idx, ev in enumerate(ev_items, start=1):
            ev_ts = clean_inline(ev.get("timestamp")) or None
            ev_type_raw = clean_inline(ev.get("evidence_type") or "unknown").lower()
            ev_text = clean_inline(ev.get("excerpt_or_description") or "")

            if ev_type_raw == "audio":
                modality = "spoken"
                is_visual = False
                is_transcript = True
            elif "on-screen" in ev_text.lower() or "label" in ev_text.lower() or ev_type_raw == "on_screen_text":
                modality = "on_screen_graphic"
                is_visual = True
                is_transcript = False
            elif ev_type_raw == "visual":
                modality = "visual_frame"
                is_visual = True
                is_transcript = False
            else:
                modality = "unverified_candidate"
                is_visual = False
                is_transcript = False

            poi_sec_id = f"{video_id}_poi_{idx:03d}_obs_{ev_idx:02d}"
            text_parts = [
                f"POI candidate: {pname}",
                f"Location: {loc}",
                f"Category: {cat}",
                f"Verification status: {v_status}",
                f"Evidence modality: {modality}",
            ]
            if flags:
                text_parts.append(f"Validation warnings: {', '.join(flags)}")
            if cost:
                text_parts.append(f"Cost: {cost}")
            if acts:
                text_parts.append(f"Activities: {acts}")
            if tips:
                text_parts.append(f"Tips: {tips}")
            if ev_text:
                text_parts.append(f"Evidence: {ev_text}")
            body = " | ".join(text_parts)

            sections.append(
                PreparedSection(
                    section_id=poi_sec_id,
                    chunk_type="poi_evidence",
                    source_type=source_type,
                    text=body,
                    original_text=ev_text or pname,
                    language="en",
                    start_timestamp=None,
                    end_timestamp=None,
                    point_timestamp=ev_ts,
                    timestamp_available=bool(ev_ts),
                    original_timestamp_raw=ev_ts,
                    source_segment_ids=[poi_sec_id],
                    verification_status=v_status,
                    caption_origin="ai_generated",
                    track_type="unknown",
                    evidence_modality=modality,
                    is_visual_evidence=is_visual,
                    is_transcript_evidence=is_transcript,
                    extra_metadata={"poi_name": pname, "flags": flags},
                )
            )
            poi_md_lines.append(f"- `{poi_sec_id}` [{ev_ts or 'timestamp unavailable'}]: {body}")

    if poi_md_lines:
        md_lines.extend(["## 4. Individual POI Observations & Validation Warnings", "", *poi_md_lines, ""])

    # 5. Individual point-in-time frame annotations (NEVER merged into a broad range!)
    frame_md_lines: list[str] = []
    for idx, fr in enumerate(data.get("frame_annotations") or [], start=1):
        if not isinstance(fr, dict):
            continue
        ts = clean_inline(fr.get("timestamp")) or None
        desc = clean_inline(fr.get("scene_description"))
        place = clean_inline(fr.get("potential_place_name")) or "unidentified"
        src = clean_inline(fr.get("name_source") or "unknown").lower()
        conf = fr.get("confidence")
        conf_str = f", confidence={conf}" if conf is not None else ""

        if "on-screen" in desc.lower() or "label" in desc.lower() or src == "written_on_screen":
            modality = "on_screen_graphic"
        elif src == "visually_inferred":
            modality = "visual_frame"
        elif src == "spoken":
            modality = "ai_inferred"  # frame annotation referencing spoken label; NOT verbatim transcript
        else:
            modality = "visual_frame"

        fr_id = f"{video_id}_frame_{idx:03d}"
        fr_text = (
            f"Visual frame observation (name_source: {src}{conf_str}; verification_status: pending). "
            f"Potential place: {place}. Scene: {desc}"
        )
        sections.append(
            PreparedSection(
                section_id=fr_id,
                chunk_type="frame_annotation",
                source_type=source_type,
                text=fr_text,
                original_text=desc,
                language="en",
                start_timestamp=None,
                end_timestamp=None,
                point_timestamp=ts,
                timestamp_available=bool(ts),
                original_timestamp_raw=ts,
                source_segment_ids=[fr_id],
                verification_status="visual_annotation_unverified",
                caption_origin="ai_generated",
                track_type="unknown",
                evidence_modality=modality,
                is_visual_evidence=True,
                is_transcript_evidence=False,
                extra_metadata={"potential_place_name": place, "name_source": src},
            )
        )
        frame_md_lines.append(f"- `{fr_id}` [{ts or 'timestamp unavailable'}]: {fr_text}")

    if frame_md_lines:
        md_lines.extend(
            ["## 5. Point-in-Time Visual Frame Annotations (Distinct from Spoken Evidence)", "", *frame_md_lines, ""]
        )

    # 6. Recorded uncertainties
    uncertainties = [clean_inline(str(u)) for u in (data.get("uncertainties") or []) if clean_inline(str(u))]
    if uncertainties:
        unc_text = "\n".join(f"- {u}" for u in uncertainties)
        unc_id = f"{video_id}_uncertainty_001"
        sections.append(
            PreparedSection(
                section_id=unc_id,
                chunk_type="uncertainty",
                source_type=source_type,
                text=unc_text,
                original_text=unc_text,
                language="en",
                start_timestamp=None,
                end_timestamp=None,
                point_timestamp=None,
                timestamp_available=False,
                original_timestamp_raw=None,
                source_segment_ids=[unc_id],
                verification_status="uncertainty_notice",
                caption_origin="ai_generated",
                track_type="unknown",
                evidence_modality="ai_inferred",
                is_visual_evidence=False,
                is_transcript_evidence=False,
            )
        )
        md_lines.extend(["## 6. Recorded Uncertainties", "", unc_text, ""])

    return PreparedDocument(
        video_id=video_id,
        source_id=source_id,
        video_url=video_url,
        title=title,
        channel_name=channel_name,
        primary_language=primary_lang,
        source_type=source_type,
        source_file=rel_source,
        caption_origin="ai_generated",
        track_type="unknown",
        is_translation=None,
        processing_status="ready" if sections else "empty",
        provenance={"model": model_name, "source_filename": rel_source, "is_markitdown": False},
        sections=sections,
        markdown_text="\n".join(md_lines).rstrip() + "\n",
    )


def adapt_caption_file(
    file_path: Path,
    video_id: str,
    channel_info: dict[str, str] | None = None,
    language_override: str | None = None,
    caption_origin_override: str | None = None,
    track_type_override: str | None = None,
) -> PreparedDocument:
    """Adapt an authorized local .srt, .vtt, or .txt caption file into PreparedDocument."""
    ch = channel_info or {}
    ext = file_path.suffix.lower()
    if ext not in {".srt", ".vtt", ".txt"}:
        raise ValueError(f"Unsupported caption file extension: {ext}")

    source_type = f"local_caption_{ext.lstrip('.')}"
    source_id = _stable_source_id(video_id, source_type, file_path.name)
    lang_inferred, origin_inferred, track_inferred, is_trans = _normalize_caption_meta_from_filename(file_path.name)
    lang = language_override or lang_inferred
    origin = caption_origin_override or origin_inferred
    track_type = track_type_override or track_inferred
    if track_type == "translated":
        is_trans = True
    elif track_type == "original":
        is_trans = False

    video_url = ch.get("canonical_url") or f"https://www.youtube.com/watch?v={video_id}"
    title = ch.get("title") or video_id
    channel_name = ch.get("channel_name") or ""

    try:
        raw_content = file_path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        return PreparedDocument(
            video_id=video_id,
            source_id=source_id,
            video_url=video_url,
            title=title,
            channel_name=channel_name,
            primary_language=lang,
            source_type=source_type,
            source_file=file_path.name,
            caption_origin=origin,
            track_type=track_type,
            is_translation=is_trans,
            processing_status="invalid",
            error_reason=str(exc),
        )

    if not raw_content.strip():
        return PreparedDocument(
            video_id=video_id,
            source_id=source_id,
            video_url=video_url,
            title=title,
            channel_name=channel_name,
            primary_language=lang,
            source_type=source_type,
            source_file=file_path.name,
            caption_origin=origin,
            track_type=track_type,
            is_translation=is_trans,
            processing_status="empty",
            error_reason="Caption file is empty",
        )

    sections: list[PreparedSection] = []
    if ext in {".srt", ".vtt"}:
        blocks = re.split(r"\r?\n\r?\n+", raw_content.strip())
        seg_num = 0
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE")):
                continue
            time_idx = -1
            match = None
            for i, ln in enumerate(lines):
                m = SRT_TIME_RE.match(ln) or VTT_SHORT_TIME_RE.match(ln)
                if m:
                    time_idx = i
                    match = m
                    break
            if match is None:
                continue
            raw_ts_line = lines[time_idx]
            groups = match.groupdict()
            sh = int(groups.get("sh") or 0)
            eh = int(groups.get("eh") or 0)
            start_ts = _format_ts_from_hms(sh, int(groups["sm"]), int(groups["ss"]))
            end_ts = _format_ts_from_hms(eh, int(groups["em"]), int(groups["es"]))
            orig_cue = "\n".join(lines[time_idx + 1 :])
            proc_cue = clean_text(orig_cue)
            if not proc_cue:
                continue
            seg_num += 1
            sec_id = f"{video_id}_{ext.lstrip('.')}_{seg_num:04d}"
            sections.append(
                PreparedSection(
                    section_id=sec_id,
                    chunk_type="transcript_segment",
                    source_type=source_type,
                    text=proc_cue,
                    original_text=orig_cue,
                    language=lang,
                    start_timestamp=start_ts,
                    end_timestamp=end_ts,
                    point_timestamp=None,
                    timestamp_available=True,
                    original_timestamp_raw=raw_ts_line,
                    source_segment_ids=[sec_id],
                    verification_status="local_caption_file",
                    caption_origin=origin,
                    track_type=track_type,
                    evidence_modality="caption",
                    is_visual_evidence=False,
                    is_transcript_evidence=True,
                )
            )
        if not sections:
            return PreparedDocument(
                video_id=video_id,
                source_id=source_id,
                video_url=video_url,
                title=title,
                channel_name=channel_name,
                primary_language=lang,
                source_type=source_type,
                source_file=file_path.name,
                caption_origin=origin,
                track_type=track_type,
                is_translation=is_trans,
                processing_status="invalid",
                error_reason="No valid SRT/VTT timestamped cue blocks found",
            )
    else:
        # TXT: parse timestamps ONLY if explicitly present on each line
        non_empty_lines = [ln.strip() for ln in raw_content.splitlines() if ln.strip()]
        explicit_hits = 0
        for idx, ln in enumerate(non_empty_lines, start=1):
            rm = TXT_EXPLICIT_RANGE_RE.match(ln)
            pm = TXT_EXPLICIT_POINT_RE.match(ln) if not rm else None
            if rm:
                explicit_hits += 1
                sec_id = f"{video_id}_txt_{idx:04d}"
                sections.append(
                    PreparedSection(
                        section_id=sec_id,
                        chunk_type="transcript_segment",
                        source_type=source_type,
                        text=clean_text(rm.group("text")),
                        original_text=rm.group("text"),
                        language=lang,
                        start_timestamp=rm.group("start"),
                        end_timestamp=rm.group("end"),
                        timestamp_available=True,
                        original_timestamp_raw=f"{rm.group('start')}-{rm.group('end')}",
                        source_segment_ids=[sec_id],
                        verification_status="local_caption_file",
                        caption_origin=origin,
                        track_type=track_type,
                        evidence_modality="caption",
                        is_transcript_evidence=True,
                    )
                )
            elif pm:
                explicit_hits += 1
                sec_id = f"{video_id}_txt_{idx:04d}"
                sections.append(
                    PreparedSection(
                        section_id=sec_id,
                        chunk_type="transcript_segment",
                        source_type=source_type,
                        text=clean_text(pm.group("text")),
                        original_text=pm.group("text"),
                        language=lang,
                        point_timestamp=pm.group("ts"),
                        timestamp_available=True,
                        original_timestamp_raw=pm.group("ts"),
                        source_segment_ids=[sec_id],
                        verification_status="local_caption_file",
                        caption_origin=origin,
                        track_type=track_type,
                        evidence_modality="caption",
                        is_transcript_evidence=True,
                    )
                )
        if explicit_hits == 0:
            # No explicit timestamps: preserve full text as ONE untimestamped transcript section
            full_clean = clean_text(raw_content)
            sec_id = f"{video_id}_txt_0001"
            sections.append(
                PreparedSection(
                    section_id=sec_id,
                    chunk_type="transcript_segment",
                    source_type=source_type,
                    text=full_clean,
                    original_text=raw_content,
                    language=lang,
                    start_timestamp=None,
                    end_timestamp=None,
                    point_timestamp=None,
                    timestamp_available=False,
                    original_timestamp_raw=None,
                    source_segment_ids=[sec_id],
                    verification_status="local_caption_file",
                    caption_origin=origin,
                    track_type=track_type,
                    evidence_modality="caption",
                    is_transcript_evidence=True,
                )
            )

    md_lines = [
        f"# {title}",
        "",
        f"- **Video ID:** `{video_id}`",
        f"- **Source Type:** `{source_type}` (`{file_path.name}`)",
        f"- **Language:** `{lang}` | **Origin:** `{origin}` | **Track:** `{track_type}`",
        "",
        "## Transcript",
        "",
    ]
    for s in sections:
        ts = (
            f"{s.start_timestamp}–{s.end_timestamp}"
            if s.start_timestamp and s.end_timestamp
            else (s.point_timestamp or "timestamp unavailable")
        )
        md_lines.append(f"- [{ts}] {s.text}")

    return PreparedDocument(
        video_id=video_id,
        source_id=source_id,
        video_url=video_url,
        title=title,
        channel_name=channel_name,
        primary_language=lang,
        source_type=source_type,
        source_file=file_path.name,
        caption_origin=origin,
        track_type=track_type,
        is_translation=is_trans,
        processing_status="ready",
        provenance={"source_filename": file_path.name, "is_markitdown": False},
        sections=sections,
        markdown_text="\n".join(md_lines) + "\n",
    )


def adapt_markitdown_markdown(
    md_path: Path,
    video_id: str,
    channel_info: dict[str, str] | None = None,
) -> PreparedDocument:
    """Adapt a genuine MarkItDown-produced transcript Markdown file.

    Rejects blocked status reports, empty files, and metadata-only files.
    """
    ch = channel_info or {}
    source_type = "markitdown_markdown"
    source_id = _stable_source_id(video_id, source_type, md_path.name)
    lang, origin, track_type, is_trans = _normalize_caption_meta_from_filename(md_path.name)
    video_url = ch.get("canonical_url") or f"https://www.youtube.com/watch?v={video_id}"
    title = ch.get("title") or video_id
    channel_name = ch.get("channel_name") or ""
    if lang == "unknown" and ch.get("declared_audio_language"):
        lang = ch["declared_audio_language"]

    try:
        raw = md_path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        return PreparedDocument(
            video_id=video_id,
            source_id=source_id,
            video_url=video_url,
            title=title,
            channel_name=channel_name,
            primary_language=lang,
            source_type=source_type,
            source_file=md_path.name,
            caption_origin=origin,
            track_type=track_type,
            is_translation=is_trans,
            processing_status="invalid",
            error_reason=str(exc),
        )

    lower = raw.lower()
    if not raw.strip():
        return PreparedDocument(
            video_id=video_id,
            source_id=source_id,
            video_url=video_url,
            title=title,
            channel_name=channel_name,
            primary_language=lang,
            source_type=source_type,
            source_file=md_path.name,
            caption_origin=origin,
            track_type=track_type,
            is_translation=is_trans,
            processing_status="empty",
            error_reason="Markdown file is empty",
        )
    if any(marker in lower for marker in BLOCKED_REPORT_MARKERS):
        return PreparedDocument(
            video_id=video_id,
            source_id=source_id,
            video_url=video_url,
            title=title,
            channel_name=channel_name,
            primary_language=lang,
            source_type=source_type,
            source_file=md_path.name,
            caption_origin=origin,
            track_type=track_type,
            is_translation=is_trans,
            processing_status="unavailable_status_report",
            error_reason="File is a blocked/status report, not transcript evidence",
        )

    # Strip headings and bullet metadata lines to extract actual body text
    body_lines: list[str] = []
    in_metadata_header = True
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("## Transcript") or s.startswith("### Transcript"):
            in_metadata_header = False
            continue
        if s.startswith("#") or s.startswith(">"):
            continue
        if in_metadata_header and re.match(r"^-\s+\*\*[^*]+:\*\*", s):
            if "detected script:** contains devanagari" in s.lower() and not lang.startswith("hi"):
                lang = "hi"
            continue
        in_metadata_header = False
        body_lines.append(s)

    cleaned_body = clean_text("\n".join(body_lines))
    if len(cleaned_body.split()) < 15:
        return PreparedDocument(
            video_id=video_id,
            source_id=source_id,
            video_url=video_url,
            title=title,
            channel_name=channel_name,
            primary_language=lang,
            source_type=source_type,
            source_file=md_path.name,
            caption_origin=origin,
            track_type=track_type,
            is_translation=is_trans,
            processing_status="invalid",
            error_reason="Insufficient body text (likely metadata-only Markdown)",
        )

    sec_id = f"{video_id}_md_0001"
    section = PreparedSection(
        section_id=sec_id,
        chunk_type="transcript_segment",
        source_type=source_type,
        text=cleaned_body,
        original_text="\n".join(body_lines),
        language=lang,
        timestamp_available=False,
        source_segment_ids=[sec_id],
        verification_status="markitdown_local_transcript",
        caption_origin=origin,
        track_type=track_type,
        evidence_modality="caption",
        is_transcript_evidence=True,
    )
    return PreparedDocument(
        video_id=video_id,
        source_id=source_id,
        video_url=video_url,
        title=title,
        channel_name=channel_name,
        primary_language=lang,
        source_type=source_type,
        source_file=md_path.name,
        caption_origin=origin,
        track_type=track_type,
        is_translation=is_trans,
        processing_status="ready",
        provenance={"source_filename": md_path.name, "is_markitdown": True},
        sections=[section],
        markdown_text=raw,
    )


def prepare_pilot_documents(
    base_dir: Path,
    video_ids: tuple[str, ...] = ("0WOAd9cdAUA", "6yCFruBXyMw"),
) -> list[PreparedDocument]:
    """Load and adapt pilot Gemini JSON outputs into Markdown under transcripts/prepared/."""
    gem_dir = base_dir / "transcripts" / "gemini"
    out_dir = base_dir / "transcripts" / "prepared"
    out_dir.mkdir(parents=True, exist_ok=True)

    channel_map = load_channel_map(base_dir / "metadata" / "videos.csv")
    validation_map = _load_validation_map(base_dir / "reports" / "evidence_validation.json")

    docs: list[PreparedDocument] = []
    for vid in video_ids:
        json_path = gem_dir / f"{vid}_analysis.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Expected pilot analysis JSON not found: {json_path}")
        doc = adapt_gemini_analysis_json(
            json_path,
            channel_info=channel_map.get(vid),
            validation_info=validation_map.get(vid),
        )
        md_out = out_dir / f"{vid}_gemini_prepared.md"
        md_out.write_text(doc.markdown_text, encoding="utf-8")
        docs.append(doc)
    return docs
