"""Simple final RAG vs. normal Gemini baseline comparison over the full ingested corpus.

Uses the exact same Gemini answer model (GEMINI_RAG_MODEL, default gemini-3.5-flash-lite)
and temperature for both RAG and non-RAG baseline runs. Writes a readable report
to reports/final_rag_vs_baseline.md and evaluations/final_rag_vs_baseline.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import load_config, require_gemini_api_key
from src.embedder import embed_query
from src.eval_metrics import summarize_answer_metrics
from src.service import TravelRAGService, make_gemini_generate_fn
from src.vector_store import open_vector_store

FINAL_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "f1_direct_spiti",
        "category": "direct_single_video",
        "language": "en",
        "in_corpus": True,
        "question": "What winter road-trip conditions, check posts, stops, and cafes are mentioned for Spiti Valley in the videos?",
    },
    {
        "id": "f2_multi_video_himalayas",
        "category": "multi_chunk_synthesis",
        "language": "en",
        "in_corpus": True,
        "question": "Compare the travel logistics, transport, and safety or weather tips shared across Kedarnath and Spiti Valley in the videos.",
    },
    {
        "id": "f3_pondicherry_or_mumbai_pune",
        "category": "direct_multi_city",
        "language": "en",
        "in_corpus": True,
        "question": "What places, food, or historical highlights are covered for Pune and Mumbai in the videos?",
    },
    {
        "id": "f4_arunachal_buddhist",
        "category": "cross_lingual_en_to_hi",
        "language": "en",
        "in_corpus": True,
        "question": "What details are shared in the videos about India's hidden Buddhist city in Arunachal Pradesh?",
    },
    {
        "id": "f5_hinglish_jaipur",
        "category": "hinglish_query",
        "language": "hinglish",
        "in_corpus": True,
        "question": "Jaipur mein tourist traps ke alawa kaun se offbeat places, hikes aur chai ya food spots bataye gaye hain?",
    },
    {
        "id": "f6_hindi_kedarnath",
        "category": "hindi_devanagari_query",
        "language": "hi",
        "in_corpus": True,
        "question": "केदारनाथ यात्रा के दौरान रजिस्ट्रेशन, रहने की लागत और मोबाइल नेटवर्क के बारे में क्या जानकारी दी गई है?",
    },
    {
        "id": "f7_ooc_thailand",
        "category": "out_of_corpus_negative",
        "language": "en",
        "in_corpus": False,
        "question": "What beach clubs, ferry schedules, and budget hostels in Phuket, Thailand are recommended in these videos?",
    },
    {
        "id": "f8_ooc_meghalaya",
        "category": "out_of_corpus_negative",
        "language": "en",
        "in_corpus": False,
        "question": "What living root bridge trek costs and homestay names in Cherrapunji, Meghalaya are shared in these videos?",
    },
]


def run_final_comparison(
    base_dir: Path,
    top_k: int | None = None,
    *,
    service: TravelRAGService | None = None,
    questions: list[dict[str, Any]] | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Compare RAG and baseline using identical model, temperature, and JSON schema.

    Accepts an injected `service` and `questions` for offline testing without live API calls.
    Separates structural metrics from human-reviewed factual correctness.
    """
    cfg = load_config(base_dir, load_env_file=(service is None))
    eff_k = cfg.retrieval_top_k if top_k is None else top_k
    qlist = questions if questions is not None else FINAL_QUESTIONS

    if service is None:
        api_key = require_gemini_api_key(base_dir)
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=cfg.api_timeout_ms),
        )
        store = open_vector_store(
            cfg.resolved_vector_db_dir,
            collection_name=cfg.collection_name,
            expected_dim=cfg.embedding_dim,
            model_name=cfg.embedding_model,
            prefer_backend=cfg.vector_backend,
            task_config=cfg.embedding_task_config,
            busy_timeout_ms=cfg.sqlite_busy_timeout_ms,
            read_only=True,
        )
        service = TravelRAGService(
            config=cfg,
            store=store,
            embed_query_fn=lambda q: embed_query(
                q,
                client=client,
                base_dir=base_dir,
                model_id=cfg.embedding_model,
                dim=cfg.embedding_dim,
                timeout_seconds=cfg.api_timeout_seconds,
                max_retries=cfg.max_retries,
                base_delay=cfg.retry_base_delay_seconds,
                max_delay=cfg.retry_max_delay_seconds,
            ),
            generate_fn=make_gemini_generate_fn(
                client,
                model_id=cfg.rag_model,
                temperature=cfg.rag_temperature,
                timeout_seconds=cfg.api_timeout_seconds,
                max_retries=cfg.max_retries,
                base_delay=cfg.retry_base_delay_seconds,
                max_delay=cfg.retry_max_delay_seconds,
            ),
        )
        print(f"Opened collection '{cfg.collection_name}' with {store.count()} chunks.", flush=True)

    results: list[dict[str, Any]] = []
    rag_by_id: dict[str, dict[str, Any]] = {}
    base_by_id: dict[str, dict[str, Any]] = {}
    for idx, q in enumerate(qlist, start=1):
        print(f"[{idx}/{len(qlist)}] {q['id']}...", flush=True)
        rag = service.answer(q["question"], top_k=eff_k)
        base = service.answer_baseline(q["question"])
        rag_by_id[q["id"]] = rag
        base_by_id[q["id"]] = base
        results.append({"question_meta": q, "rag": rag, "baseline": base})

    now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rag_model = service.config.rag_model
    emb_model = service.config.embedding_model
    emb_dim = service.config.embedding_dim
    collection_name = service.store.collection_name

    payload = {
        "generated_at": now_iso,
        "collection_name": collection_name,
        "total_chunks_in_db": service.store.count(),
        "vector_store_backend": service.store.backend_name,
        "embedding_model": emb_model,
        "embedding_dim": emb_dim,
        "answer_model": rag_model,
        "temperature": service.config.rag_temperature,
        "shared_output_schema": True,
        "top_k": eff_k,
        "rag_structural_metrics": summarize_answer_metrics(
            qlist, rag_by_id, metadata={"mode": "rag", "model": rag_model}
        ),
        "baseline_structural_metrics": summarize_answer_metrics(
            qlist, base_by_id, metadata={"mode": "baseline_no_rag", "model": rag_model}
        ),
        "human_review": {
            "factual_correctness": "requires_human_review",
            "semantic_entailment": "requires_human_review",
        },
        "results": results,
    }
    if not write_outputs:
        return payload

    eval_path = base_dir / "evaluations" / "final_rag_vs_baseline.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Final YouTube RAG POC — RAG vs. Baseline Evaluation Report",
        "",
        f"- **Generated at (UTC):** `{now_iso}`",
        f"- **Vector collection:** `{collection_name}` (`{service.store.count()}` total chunks, backend `{service.store.backend_name}`)",
        f"- **Embedding model:** `{emb_model}` (`{emb_dim}` dims)",
        f"- **Answer model (identical for RAG & baseline):** `{rag_model}` (temperature `{service.config.rag_temperature}`, shared JSON schema)",
        f"- **Questions compared:** `{len(results)}`",
        "- **Factual correctness / semantic entailment:** `requires_human_review` (not inferred from structural citation checks)",
        "",
        "## 1. Measured Structural Summary",
        "",
        "| Question ID | Category | Lang | Top Sim | Unique Videos | RAG Schema | Base Schema | Exact Vis Cits | Src-Level Cits | Invalid Cits | Cit Ref Validity | Traceable |",
        "|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        qm = r["question_meta"]
        rag = r["rag"]
        base = r["baseline"]
        cv = rag["citation_validation"]
        top_sim = max((c["similarity"] for c in rag["retrieved_chunks"]), default=0.0)
        uniq_vids = len({c["video_id"] for c in rag["retrieved_chunks"]})
        lines.append(
            f"| `{qm['id']}` | `{qm['category']}` | `{qm['language']}` | {top_sim:.3f} | {uniq_vids} | "
            f"{'yes' if rag['schema_valid'] else 'no'} | {'yes' if base['schema_valid'] else 'no'} | "
            f"{len(cv['valid_visible_citations'])} | {len(cv.get('source_level_citations') or [])} | "
            f"{len(cv['invalid_citations'])} | {cv['citation_reference_validity']:.2f} | "
            f"{'yes' if cv['fully_traceable'] else 'no'} |"
        )

    lines.extend(["", "## 2. Side-by-Side Answers", ""])
    for r in results:
        qm = r["question_meta"]
        rag = r["rag"]
        base = r["baseline"]
        lines.extend(
            [
                f"### `{qm['id']}` ({qm['category']})",
                "",
                f"**Question:** {qm['question']}",
                "",
                "**Retrieved sources:** "
                + ", ".join(
                    f"{c['citation']} (`sim={c['similarity']}`, `{c['chunk_type']}`, `{c['verification_status']}`)"
                    for c in rag["retrieved_chunks"]
                ),
                "",
                f"**RAG Answer (`{rag_model}`):**",
                "",
                rag["answer"],
                "",
                f"**Normal Gemini Baseline (`{rag_model}`, no corpus context, same JSON schema):**",
                "",
                base["answer"],
                "",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Observations & Limitations",
            "",
            "- Measured structural metrics (schema validity, top similarity, exact visible citation validity, traceability) are strictly separated from human-reviewed factual correctness.",
            "- Citing sources does not by itself prove accuracy or semantic entailment (`requires_human_review`).",
            "- MarkItDown's built-in `YouTubeConverter` omits per-segment timestamps, so MarkItDown chunks require exact chunk-ID citations (`[video_id | timestamp unavailable | cid:<chunk_id>]`) while preserved Gemini pilot chunks retain exact timestamps.",
            "",
        ]
    )
    report_path = base_dir / "reports" / "final_rag_vs_baseline.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved -> {report_path.as_posix()} & {eval_path.as_posix()}", flush=True)
    return payload


if __name__ == "__main__":
    run_final_comparison(Path(__file__).resolve().parent.parent)
