"""Extensible retrieval and answer-level evaluation metrics.

Strictly separates:
- Retrieval IR metrics (Precision@k, Recall@k, MRR, nDCG@k, OOC false retrieval rate)
- Answer-level metrics (structural citation validity, claim coverage, schema validity,
  refusal accuracy, latency)
- Human-review placeholders (factual accuracy, hallucination judgment — never auto-claimed!).
"""

from __future__ import annotations

import math
from typing import Any


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return round(hits / k, 4)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for cid in set(top) if cid in relevant_ids)
    return round(hits / len(relevant_ids), 4)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], graded_relevance: dict[str, float], k: int) -> float:
    """Compute nDCG@k using graded relevance gains (defaults missing IDs to 0.0)."""
    if k <= 0 or not graded_relevance:
        return 0.0
    dcg = 0.0
    for idx, cid in enumerate(retrieved_ids[:k], start=1):
        rel = float(graded_relevance.get(cid, 0.0))
        if rel > 0.0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1)

    ideal_rels = sorted((float(v) for v in graded_relevance.values() if float(v) > 0.0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)


def evaluate_retrieval_run(
    cases: list[dict[str, Any]],
    results_by_id: dict[str, dict[str, Any]],
    *,
    k: int = 6,
    ooc_similarity_threshold: float | None = None,
) -> dict[str, Any]:
    """Aggregate retrieval IR metrics separately for in-corpus and out-of-corpus cases."""
    in_corpus_p: list[float] = []
    in_corpus_r: list[float] = []
    in_corpus_rr: list[float] = []
    in_corpus_ndcg: list[float] = []
    ooc_total = 0
    ooc_false_retrievals = 0
    per_case: list[dict[str, Any]] = []

    for case in cases:
        qid = str(case["id"])
        res = results_by_id.get(qid) or {}
        retrieved_ids = [str(c["chunk_id"]) for c in (res.get("retrieved_chunks") or [])]
        top_sim = max((float(c.get("similarity", 0.0)) for c in (res.get("retrieved_chunks") or [])), default=0.0)
        in_corpus = bool(case.get("in_corpus", True))

        if in_corpus:
            graded = case.get("graded_relevance") or {}
            rel_ids = set(case.get("expected_relevant_chunk_ids") or []) | {
                cid for cid, g in graded.items() if float(g) > 0
            }
            if not graded and rel_ids:
                graded = {cid: 1.0 for cid in rel_ids}
            if rel_ids:
                p = precision_at_k(retrieved_ids, rel_ids, k)
                r = recall_at_k(retrieved_ids, rel_ids, k)
                rr = reciprocal_rank(retrieved_ids, rel_ids)
                nd = ndcg_at_k(retrieved_ids, graded, k)
                in_corpus_p.append(p)
                in_corpus_r.append(r)
                in_corpus_rr.append(rr)
                in_corpus_ndcg.append(nd)
                per_case.append(
                    {"id": qid, "in_corpus": True, "precision_at_k": p, "recall_at_k": r, "mrr": rr, "ndcg_at_k": nd}
                )
            else:
                per_case.append({"id": qid, "in_corpus": True, "status": "missing_human_relevance_labels"})
        else:
            ooc_total += 1
            false_ret = False
            if res.get("retrieval_status") == "ok" and retrieved_ids:
                if ooc_similarity_threshold is None or top_sim >= ooc_similarity_threshold:
                    false_ret = True
            if false_ret:
                ooc_false_retrievals += 1
            per_case.append(
                {
                    "id": qid,
                    "in_corpus": False,
                    "retrieval_status": res.get("retrieval_status"),
                    "top_similarity": round(top_sim, 4),
                    "false_retrieval": false_ret,
                }
            )

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "k": k,
        "in_corpus_labelled_count": len(in_corpus_p),
        "mean_precision_at_k": _mean(in_corpus_p),
        "mean_recall_at_k": _mean(in_corpus_r),
        "mean_mrr": _mean(in_corpus_rr),
        "mean_ndcg_at_k": _mean(in_corpus_ndcg),
        "out_of_corpus_count": ooc_total,
        "out_of_corpus_false_retrieval_rate": round(ooc_false_retrievals / ooc_total, 4) if ooc_total > 0 else None,
        "per_case": per_case,
    }


def summarize_answer_metrics(
    cases: list[dict[str, Any]],
    results_by_id: dict[str, dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize structural answer-level metrics WITHOUT claiming factual correctness."""
    schema_valid = 0
    fully_traceable = 0
    refusal_hits = 0
    ooc_total = 0
    latencies: list[float] = []
    syn_vals: list[float] = []
    ref_vals: list[float] = []
    cov_vals: list[float] = []

    for case in cases:
        res = results_by_id.get(str(case["id"])) or {}
        if res.get("schema_valid") is True:
            schema_valid += 1
        cv = res.get("citation_validation") or {}
        if cv.get("fully_traceable") is True:
            fully_traceable += 1
        if "citation_syntax_validity" in cv:
            syn_vals.append(float(cv["citation_syntax_validity"]))
        if "citation_reference_validity" in cv:
            ref_vals.append(float(cv["citation_reference_validity"]))
        if "claim_evidence_coverage" in cv:
            cov_vals.append(float(cv["claim_evidence_coverage"]))
        lat = (res.get("latencies_ms") or {}).get("total_ms")
        if lat is not None:
            latencies.append(float(lat))
        if not bool(case.get("in_corpus", True)):
            ooc_total += 1
            if res.get("evidence_status") == "insufficient_evidence":
                refusal_hits += 1

    n = len(cases)
    return {
        "run_metadata": metadata or {},
        "total_cases": n,
        "schema_valid_rate": round(schema_valid / n, 4) if n else None,
        "fully_traceable_rate": round(fully_traceable / n, 4) if n else None,
        "mean_citation_syntax_validity": round(sum(syn_vals) / len(syn_vals), 4) if syn_vals else None,
        "mean_citation_reference_validity": round(sum(ref_vals) / len(ref_vals), 4) if ref_vals else None,
        "mean_claim_evidence_coverage": round(sum(cov_vals) / len(cov_vals), 4) if cov_vals else None,
        "out_of_corpus_refusal_rate": round(refusal_hits / ooc_total, 4) if ooc_total else None,
        "mean_total_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "factual_correctness": "requires_human_review",
        "semantic_entailment": "requires_human_review",
    }
