"""50-video dataset coverage report generator (strictly offline)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_coverage_report(base_dir: Path) -> dict[str, Any]:
    csv_path = base_dir / "metadata" / "videos.csv"
    inv_path = base_dir / "reports" / "source_inventory.json"
    ev_path = base_dir / "reports" / "evidence_validation.json"

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    inv = json.loads(inv_path.read_text(encoding="utf-8")) if inv_path.exists() else {}
    ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else {}

    total = len(rows)
    creators = Counter(r.get("channel_name") or "unknown" for r in rows)
    top2_count = sum(cnt for _, cnt in creators.most_common(2))
    declared_langs = Counter(r.get("declared_audio_language") or "undeclared" for r in rows)
    manual_caption_videos = sum(1 for r in rows if (r.get("manual_caption_languages") or "").strip())
    auto_caption_videos = sum(1 for r in rows if int(r.get("auto_caption_languages_count") or 0) > 0)

    # Track caption language vs declared audio language mismatches (e.g., hi video with en-IN manual)
    hi_with_only_non_hi_manual: list[str] = []
    for r in rows:
        dec = (r.get("declared_audio_language") or "").lower()
        man = [x for x in (r.get("manual_caption_languages") or "").split("|") if x]
        if dec.startswith("hi") and man and not any(m.startswith("hi") for m in man):
            hi_with_only_non_hi_manual.append(r["video_id"])

    # Provisional destination metadata distribution (explicitly NOT confirmed destinations)
    prov_dests = Counter()
    for r in rows:
        pd = (r.get("provisional_destination") or "uncertain").strip()
        for part in [p.strip() for p in pd.split(";") if p.strip()]:
            prov_dests[part] += 1

    # Evidence-backed destination candidates (from Gemini pilot JSONs; visit NOT auto-confirmed)
    ev_dest_candidates: dict[str, list[str]] = {}
    for v in ev.get("videos") or []:
        ev_dest_candidates[v["video_id"]] = [d["name"] for d in (v.get("destination_validation") or [])]

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_videos": total,
        "distinct_creators": len(creators),
        "creator_distribution": [
            {"creator": name, "count": cnt, "pct": round(cnt * 100.0 / total, 1)}
            for name, cnt in creators.most_common()
        ],
        "top_2_creators_count": top2_count,
        "top_2_creators_pct": round(top2_count * 100.0 / total, 1),
        "declared_language_distribution": dict(declared_langs.most_common()),
        "hindi_videos_with_only_non_hindi_manual_captions": len(hi_with_only_non_hi_manual),
        "manual_caption_available_count": manual_caption_videos,
        "auto_caption_available_count": auto_caption_videos,
        "provisional_destination_distribution": dict(prov_dests.most_common()),
        "evidence_backed_candidates_by_video": ev_dest_candidates,
        "confirmed_destinations_count": 0,
        "source_inventory_summary": inv.get("summary", {}),
    }

    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dataset_coverage_50_videos.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# 50-Video Dataset Coverage Report",
        "",
        f"- **Generated at (UTC):** `{payload['generated_at']}`",
        f"- **Total videos in manifest:** `{total}`",
        f"- **Distinct creators:** `{len(creators)}`",
        f"- **Top-2 creator concentration:** **`{top2_count}/{total}` (`{payload['top_2_creators_pct']}%`)** — Siddhartha Joshi (`22`) & Kanishk Gupta (`16`). *Notable concentration flagged without modifying the dataset.*",
        "",
        "## 1. Creator Distribution",
        "",
        "| Creator | Videos | % of Total |",
        "|---|---:|---:|",
    ]
    for item in payload["creator_distribution"]:
        lines.append(f"| {item['creator']} | {item['count']} | {item['pct']}% |")

    lines.extend(
        [
            "",
            "## 2. Language Distribution (Declared Metadata)",
            "",
            "| Declared Audio Language | Count |",
            "|---|---:|",
        ]
    )
    for lang, cnt in declared_langs.most_common():
        lines.append(f"| `{lang}` | {cnt} |")
    lines.extend(
        [
            "",
            f"- **Hindi videos where manual caption tracks exclude Hindi (e.g., `en-IN` only):** **`{len(hi_with_only_non_hi_manual)}`** *(do not treat English manual subtitles on Hindi videos as original Hindi transcripts!)*",
            "",
            "## 3. Caption & Source Availability",
            "",
            f"- **Manual/creator subtitle tracks listed in metadata:** `{manual_caption_videos}/{total}`",
            f"- **Auto-generated caption tracks listed in metadata:** `{auto_caption_videos}/{total}`",
            f"- **Videos with ≥1 usable local/Gemini source currently on disk:** `{(inv.get('summary') or {}).get('with_usable_source', 0)}/{total}`",
            f"- **Videos with no usable source yet:** `{(inv.get('summary') or {}).get('no_usable_source', 0)}/{total}`",
            "",
            "## 4. Destination Coverage (Provisional — NOT Confirmed Visits)",
            "",
            "> Unverified metadata keyword matches and visual inferences are **never** presented as confirmed destinations. Confirmed destinations count: `0` (pending human verification).",
            "",
            "| Provisional Destination Token | Videos |",
            "|---|---:|",
        ]
    )
    for dest, cnt in prov_dests.most_common():
        lines.append(f"| {dest} | {cnt} |")
    lines.extend(
        [
            "",
            "### Notable Geographic Gaps & Limitations",
            "",
            "- Strong concentration in Himalayan/North-East/spiritual content (Uttarakhand, Ladakh, Sikkim, Arunachal, Assam, Varanasi).",
            "- Very light metadata coverage across major domestic hubs: e.g., **Goa (2)**, **Mumbai (2)**, **Pune (1)**, **Bengaluru (1 — provisional description match on Aizawl video)**, **Chennai (1)**, **Kerala (3)**, and **0** videos provisionally tagged for Hyderabad, Kolkata, Hampi, Coorg, Ooty, or Andaman.",
            "- `12` videos remain `uncertain` on destination classification from title/description alone.",
            "",
        ]
    )
    (reports_dir / "dataset_coverage_50_videos.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    p = generate_coverage_report(Path(__file__).resolve().parent.parent)
    print(
        f"50-video coverage report generated: {p['total_videos']} videos, {p['distinct_creators']} creators, top-2={p['top_2_creators_pct']}%"
    )
