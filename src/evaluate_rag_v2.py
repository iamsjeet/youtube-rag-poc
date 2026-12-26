"""Versioned RAG evaluation v2 (evidence-level retrieval & strict citation audit).

Never overwrites historical pilot results (evaluations/rag_vs_baseline.json or
reports/rag_evaluation_report.md). Audits cached pilot answers strictly offline
with ZERO live API calls, computing:
- Exact citation integrity (valid/invalid/missing, precision, coverage, fully_traceable)
- Evidence-level retrieval metrics (precision@k, recall@k, MRR) where gold IDs exist
- Clear human-review flags where gold evidence requires manual annotation
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.citations import build_citation_registry, validate_answer_citations

# Evidence-level gold mappings derived directly from actual stored pilot chunks
# (chunks/chunks.jsonl). Uncertain/ambiguous items explicitly set human_review_required=True.
GOLD_EVIDENCE_V2: dict[str, dict[str, Any]] = {
    "q1_varanasi_experience": {
        "gold_video_ids": ["0WOAd9cdAUA"],
        "gold_keywords_in_chunk": ["dark veil", "camera down", "ganges", "cremation"],
        "gold_chunk_types": ["transcript_segment", "poi_evidence"],
        "human_review_required": True,
    },
    "q2_deccan_odyssey_and_bollywood": {
        "gold_video_ids": ["0WOAd9cdAUA"],
        "gold_keywords_in_chunk": ["deccan odyssey", "bollywood studios"],
        "gold_chunk_types": ["transcript_segment", "poi_evidence", "travel_summary"],
        "human_review_required": True,
    },
    "q3_taj_mahal_visual_vs_spoken": {
        "gold_video_ids": ["0WOAd9cdAUA"],
        "gold_keywords_in_chunk": ["taj mahal", "reflection shot"],
        "gold_chunk_types": ["frame_annotation", "poi_evidence"],
        "human_review_required": False,
    },
    "q4_kedarnath_costs_transport": {
        "gold_video_ids": ["6yCFruBXyMw"],
        "gold_keywords_in_chunk": ["₹50", "₹10,000", "₹2,000", "17"],
        "gold_chunk_types": ["transcript_segment", "travel_summary"],
        "human_review_required": False,
    },
    "q5_kedarnath_sim_payments": {
        "gold_video_ids": ["6yCFruBXyMw"],
        "gold_keywords_in_chunk": ["jio", "airtel", "upi"],
        "gold_chunk_types": ["transcript_segment", "travel_summary"],
        "human_review_required": False,
    },
    "q6_cross_lingual_hindi_to_en": {
        "gold_video_ids": ["6yCFruBXyMw"],
        "gold_keywords_in_chunk": ["पांडवों", "शंकराचार्य", "1300", "1850"],
        "gold_chunk_types": ["transcript_segment"],
        "human_review_required": True,
    },
    "q7_hinglish_query": {
        "gold_video_ids": ["6yCFruBXyMw"],
        "gold_keywords_in_chunk": ["सोनप्रयाग", "गौरीकुंड", "रजिस्ट्रेशन", "tatva", "bhandara"],
        "gold_chunk_types": ["transcript_segment", "travel_summary"],
        "human_review_required": True,
    },
    "q8_out_of_corpus_goa": {
        "gold_video_ids": [],
        "gold_keywords_in_chunk": [],
        "gold_chunk_types": [],
        "human_review_required": False,
    },
    "q9_out_of_corpus_spiti": {
        "gold_video_ids": [],
        "gold_keywords_in_chunk": [],
        "gold_chunk_types": [],
        "human_review_required": False,
    },
}


def compute_retrieval_metrics(
    retrieved_chunks: list[dict[str, Any]],
    relevant_chunk_ids: set[str],
) -> dict[str, Any]:
    if not relevant_chunk_ids:
        return {"precision_at_k": None, "recall_at_k": None, "mrr": None, "relevant_retrieved": 0, "gold_count": 0}
    k = len(retrieved_chunks)
    hits = [r["chunk_id"] in relevant_chunk_ids for r in retrieved_chunks]
    rel_found = sum(1 for h in hits if h)
    mrr = 0.0
    for idx, h in enumerate(hits, start=1):
        if h:
            mrr = round(1.0 / idx, 4)
            break
    return {
        "precision_at_k": round(rel_found / k, 4) if k else 0.0,
        "recall_at_k": round(rel_found / len(relevant_chunk_ids), 4),
        "mrr": mrr,
        "relevant_retrieved": rel_found,
        "gold_count": len(relevant_chunk_ids),
    }


def _match_gold_chunks(chunks: list[dict[str, Any]], spec: dict[str, Any]) -> set[str]:
    gold_vids = set(spec.get("gold_video_ids") or [])
    if not gold_vids:
        return set()
    keywords = [k.lower() for k in (spec.get("gold_keywords_in_chunk") or [])]
    allowed_types = set(spec.get("gold_chunk_types") or [])
    matched: set[str] = set()
    for ch in chunks:
        if ch.get("video_id") not in gold_vids:
            continue
        if allowed_types and ch.get("chunk_type") not in allowed_types:
            continue
        text_low = (ch.get("text") or "").lower()
        if any(kw in text_low for kw in keywords):
            matched.add(ch["chunk_id"])
    return matched


def run_offline_eval_v2(base_dir: Path) -> dict[str, Any]:
    pilot_eval_path = base_dir / "evaluations" / "rag_vs_baseline.json"
    pilot_chunks_path = base_dir / "chunks" / "chunks.jsonl"
    pilot_eval = json.loads(pilot_eval_path.read_text(encoding="utf-8"))
    pilot_chunks = [json.loads(ln) for ln in pilot_chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunk_by_id = {c["chunk_id"]: c for c in pilot_chunks}

    eval_questions_v2: list[dict[str, Any]] = []
    audited_results: list[dict[str, Any]] = []
    by_lang: dict[str, list[float]] = defaultdict(list)

    for item in pilot_eval.get("results") or []:
        qm = item["question_meta"]
        qid = qm["id"]
        spec = GOLD_EVIDENCE_V2.get(qid, {})
        gold_ids = sorted(_match_gold_chunks(pilot_chunks, spec))

        eval_questions_v2.append(
            {
                **qm,
                "gold_chunk_ids_v1_pilot": gold_ids,
                "gold_chunk_types": spec.get("gold_chunk_types", []),
                "human_review_required": spec.get("human_review_required", True),
            }
        )

        # Build exact citation registry from the actually retrieved chunks of that pilot run
        retrieved_raw = item["rag"].get("retrieved_chunks") or []
        enriched_retrieved: list[dict[str, Any]] = []
        for rc in retrieved_raw:
            full_ch = chunk_by_id.get(rc["chunk_id"], {})
            enriched_retrieved.append(
                {
                    "chunk_id": rc["chunk_id"],
                    "metadata": full_ch
                    or {
                        "video_id": rc.get("video_id", ""),
                        "chunk_type": rc.get("chunk_type", ""),
                        "verification_status": rc.get("verification_status", ""),
                    },
                }
            )
        registry = build_citation_registry(enriched_retrieved)
        cit_val = validate_answer_citations(item["rag"].get("answer") or "", registry)
        ret_metrics = compute_retrieval_metrics(retrieved_raw, set(gold_ids))

        if ret_metrics["recall_at_k"] is not None:
            by_lang[qm.get("query_language", "unknown")].append(ret_metrics["recall_at_k"])

        audited_results.append(
            {
                "question_id": qid,
                "category": qm.get("category"),
                "query_language": qm.get("query_language"),
                "expected_in_corpus": qm.get("expected_in_corpus", True),
                "human_review_required": spec.get("human_review_required", True),
                "gold_chunk_ids_count": len(gold_ids),
                "retrieval_metrics": ret_metrics,
                "citation_audit": {
                    "valid_count": len(cit_val["valid_citations"]),
                    "invalid_count": len(cit_val["invalid_citations"]),
                    "invalid_citations": cit_val["invalid_citations"],
                    "citation_precision": cit_val["citation_precision"],
                    "fully_traceable": cit_val["fully_traceable"],
                },
                "rag_declares_insufficient": item.get("metrics", {}).get("rag_declares_insufficient"),
            }
        )

    # Write versioned v2 question benchmark & offline audit (never overwrites v1!)
    (base_dir / "evaluations" / "eval_questions_v2.json").write_text(
        json.dumps(eval_questions_v2, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    in_corpus = [r for r in audited_results if r["expected_in_corpus"]]
    avg_p = round(
        sum(
            r["retrieval_metrics"]["precision_at_k"]
            for r in in_corpus
            if r["retrieval_metrics"]["precision_at_k"] is not None
        )
        / max(1, len(in_corpus)),
        4,
    )
    avg_r = round(
        sum(
            r["retrieval_metrics"]["recall_at_k"]
            for r in in_corpus
            if r["retrieval_metrics"]["recall_at_k"] is not None
        )
        / max(1, len(in_corpus)),
        4,
    )
    avg_mrr = round(
        sum(r["retrieval_metrics"]["mrr"] for r in in_corpus if r["retrieval_metrics"]["mrr"] is not None)
        / max(1, len(in_corpus)),
        4,
    )
    fully_trace = sum(1 for r in in_corpus if r["citation_audit"]["fully_traceable"])
    total_invalid_cits = sum(r["citation_audit"]["invalid_count"] for r in audited_results)

    summary = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "historical_source": "evaluations/rag_vs_baseline.json (preserved untouched)",
        "live_api_calls_made": 0,
        "in_corpus_questions": len(in_corpus),
        "avg_precision_at_k": avg_p,
        "avg_recall_at_k": avg_r,
        "avg_mrr": avg_mrr,
        "fully_traceable_in_corpus": f"{fully_trace}/{len(in_corpus)}",
        "total_invalid_citations_detected": total_invalid_cits,
        "recall_by_query_language": {lang: round(sum(vals) / len(vals), 4) for lang, vals in by_lang.items()},
        "results": audited_results,
    }
    (base_dir / "evaluations" / "rag_eval_v2_offline_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# RAG Evaluation Report v2 — Strict Citation & Evidence-Level Audit",
        "",
        f"- **Generated at (UTC):** `{summary['generated_at']}`",
        "- **Historical v1 results preserved untouched:** `evaluations/rag_vs_baseline.json`, `reports/rag_evaluation_report.md`",
        "- **Live API calls made:** `0` (strict offline audit over saved v1 pilot answers)",
        "",
        "## 1. Aggregate Evidence-Level & Citation Metrics (In-Corpus)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Mean Precision@6 | `{avg_p}` |",
        f"| Mean Recall@6 | `{avg_r}` |",
        f"| Mean MRR | `{avg_mrr}` |",
        f"| Fully traceable answers (strict registry) | `{fully_trace}/{len(in_corpus)}` |",
        f"| Invalid / combined citations caught by strict validator | `{total_invalid_cits}` |",
        "",
        "## 2. Per-Question Audit Table",
        "",
        "| Question ID | Lang | P@6 | R@6 | MRR | Valid Cits | Invalid Cits | Cit Precision | Traceable | Human Review |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in audited_results:
        rm = r["retrieval_metrics"]
        ca = r["citation_audit"]
        p_s = f"{rm['precision_at_k']:.2f}" if rm["precision_at_k"] is not None else "n/a"
        r_s = f"{rm['recall_at_k']:.2f}" if rm["recall_at_k"] is not None else "n/a"
        m_s = f"{rm['mrr']:.2f}" if rm["mrr"] is not None else "n/a"
        lines.append(
            f"| `{r['question_id']}` | `{r['query_language']}` | {p_s} | {r_s} | {m_s} | "
            f"{ca['valid_count']} | {ca['invalid_count']} | {ca['citation_precision']:.2f} | "
            f"{'yes' if ca['fully_traceable'] else 'no'} | {'yes' if r['human_review_required'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## 3. Why Strict v2 Caught Issues v1 Missed",
            "",
            "- Historical v1 used regex counting (`CITATION_RE`), which happily counted combined multi-source brackets like `[6yCFruBXyMw @ 25:47–29:45, 6yCFruBXyMw @ timestamp unavailable]` as valid citations.",
            "- v2 strictly rejects combined multi-source brackets, unretrieved chunk IDs, invented video IDs, and invented timestamps.",
            "- The new `src/rag_qa.py` structured prompt + allowed-citation registry prevents these issues on all future live runs.",
            "- **Human review remains required:** automated citation/overlap metrics do not prove factual correctness.",
            "",
        ]
    )
    (base_dir / "reports" / "rag_evaluation_report_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_offline_eval_v2(Path(__file__).resolve().parent.parent)
    print(
        f"v2 offline audit complete: P@6={res['avg_precision_at_k']} R@6={res['avg_recall_at_k']} MRR={res['avg_mrr']} invalid_cits={res['total_invalid_citations_detected']}"
    )
