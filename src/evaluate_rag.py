"""Fixed RAG vs. non-RAG baseline evaluation harness.

Runs the identical answer model (GEMINI_RAG_MODEL, default gemini-3.5-flash-lite)
and temperature on both RAG and non-RAG baseline across evaluations/eval_questions.json.
Saves evaluations/rag_vs_baseline.json and reports/rag_evaluation_report.md.
Reuses cached evaluation results unless --force is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.embedder import DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL
from src.rag_qa import DEFAULT_RAG_MODEL, answer_with_rag, answer_without_rag
from src.vector_store import open_vector_store

CITATION_RE = re.compile(r"\[[A-Za-z0-9_-]{11}\s*@\s*[^\]]+\]")
INSUFFICIENCY_RE = re.compile(
    r"(?:does not contain sufficient|not enough evidence|insufficient evidence|"
    r"not mentioned in the (?:provided|retrieved|available)|no information about|"
    r"not covered in the (?:provided|retrieved|available)|cannot answer .* from the (?:provided|retrieved|available)|"
    r"two-video corpus does not)",
    re.I,
)


def compute_deterministic_metrics(
    q: dict[str, Any], rag_res: dict[str, Any], base_res: dict[str, Any]
) -> dict[str, Any]:
    """Compute observable structural metrics (never claims automatic WER/factual proof)."""
    rag_ans = rag_res.get("answer") or ""
    base_ans = base_res.get("answer") or ""
    rag_citations = CITATION_RE.findall(rag_ans)
    base_citations = CITATION_RE.findall(base_ans)

    retrieved_vids = {c.get("video_id") for c in (rag_res.get("retrieved_chunks") or [])}
    target_vids = set(q.get("target_videos") or [])
    target_vid_retrieved = bool(target_vids & retrieved_vids) if target_vids else None

    rag_declares_insufficient = bool(INSUFFICIENCY_RE.search(rag_ans))
    base_declares_insufficient = bool(INSUFFICIENCY_RE.search(base_ans))

    return {
        "rag_has_citations": len(rag_citations) > 0,
        "rag_citation_count": len(rag_citations),
        "baseline_has_citations": len(base_citations) > 0,
        "target_video_retrieved": target_vid_retrieved,
        "top_similarity": max((c.get("similarity", 0.0) for c in (rag_res.get("retrieved_chunks") or [])), default=0.0),
        "rag_declares_insufficient": rag_declares_insufficient,
        "baseline_declares_insufficient": base_declares_insufficient,
        "insufficiency_check_passed": (rag_declares_insufficient if not q.get("expected_in_corpus", True) else None),
        "rag_word_count": len(rag_ans.split()),
        "baseline_word_count": len(base_ans.split()),
    }


def write_evaluation_report(eval_payload: dict[str, Any], report_path: Path) -> None:
    """Write human-readable reports/rag_evaluation_report.md."""
    items = eval_payload["results"]
    in_corpus = [r for r in items if r["question_meta"].get("expected_in_corpus", True)]
    out_corpus = [r for r in items if not r["question_meta"].get("expected_in_corpus", True)]

    rag_cited = sum(1 for r in in_corpus if r["metrics"]["rag_has_citations"])
    target_hits = sum(1 for r in in_corpus if r["metrics"]["target_video_retrieved"])
    refusals_ok = sum(1 for r in out_corpus if r["metrics"]["rag_declares_insufficient"])

    lines = [
        "# RAG vs. Non-RAG Baseline Evaluation Report (Two-Video Pilot)",
        "",
        f"- **Generated at (UTC):** `{eval_payload['generated_at']}`",
        "- **Corpus scope:** Two-video downstream pilot (`0WOAd9cdAUA`, `6yCFruBXyMw` — **NOT** the full 50-video corpus)",
        f"- **Embedding model:** `{eval_payload['embedding_model']}` (`{eval_payload['embedding_dim']}` dims)",
        f"- **Vector store backend:** `{eval_payload['vector_store_backend']}` (`{eval_payload['vector_store_path']}`)",
        f"- **Answer model (identical for RAG & baseline):** `{eval_payload['rag_model']}`",
        f"- **Questions evaluated:** `{len(items)}` (`{len(in_corpus)}` in-corpus, `{len(out_corpus)}` out-of-corpus negative controls)",
        "",
        "> **Note:** Automatic metrics below measure structural traceability (citations, target-video recall, insufficiency refusal). They do **not** claim verified factual accuracy without human review of the evidence excerpts below.",
        "",
        "## 1. Headline Structural Metrics",
        "",
        "| Metric | RAG | Non-RAG Baseline |",
        "|---|---:|---:|",
        f"| In-corpus answers with `[video_id @ ts]` citations | **{rag_cited}/{len(in_corpus)}** | 0/{len(in_corpus)} |",
        f"| In-corpus target video retrieved in top-k | **{target_hits}/{len(in_corpus)}** | n/a (no corpus access) |",
        f"| Out-of-corpus negative controls honestly refused | **{refusals_ok}/{len(out_corpus)}** | {sum(1 for r in out_corpus if r['metrics']['baseline_declares_insufficient'])}/{len(out_corpus)} |",
        "",
        "## 2. Per-Question Summary Table",
        "",
        "| ID | Category | Lang | Target Hit | Top Sim | RAG Cited | RAG Refused | Base Refused | RAG Words | Base Words |",
        "|---|---|---|---|---:|---|---|---|---|---|",
    ]
    for r in items:
        qm = r["question_meta"]
        m = r["metrics"]
        hit = (
            "yes" if m["target_video_retrieved"] is True else ("no" if m["target_video_retrieved"] is False else "n/a")
        )
        lines.append(
            f"| `{qm['id']}` | `{qm['category']}` | `{qm['query_language']}` | {hit} | "
            f"{m['top_similarity']:.3f} | {'yes' if m['rag_has_citations'] else 'no'} ({m['rag_citation_count']}) | "
            f"{'yes' if m['rag_declares_insufficient'] else 'no'} | {'yes' if m['baseline_declares_insufficient'] else 'no'} | "
            f"{m['rag_word_count']} | {m['baseline_word_count']} |"
        )

    lines.extend(["", "## 3. Side-by-Side Answers & Human Review Evidence", ""])
    for r in items:
        qm = r["question_meta"]
        rag = r["rag"]
        base = r["baseline"]
        lines.extend(
            [
                f"### `{qm['id']}` — {qm['category']}",
                "",
                f"**Question:** {qm['question']}",
                "",
                "**Expected evidence points (from source JSONs):**",
            ]
        )
        for ep in qm.get("expected_evidence_points") or []:
            lines.append(f"- {ep}")
        lines.extend(
            [
                "",
                f"**Retrieved chunks (`top_k={rag['top_k']}`):**",
            ]
        )
        for ch in rag.get("retrieved_chunks") or []:
            lines.append(
                f"- {ch['citation']} (`sim={ch['similarity']}`, `type={ch['chunk_type']}`, `lang={ch['language']}`, `status={ch['verification_status']}`)"
            )
        lines.extend(
            [
                "",
                f"**RAG Answer (`{rag['model']}`):**",
                "",
                rag["answer"],
                "",
                f"**Non-RAG Baseline Answer (`{base['model']}`, no corpus access):**",
                "",
                base["answer"],
                "",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Known Limitations",
            "",
            "- Two-video corpus (`0WOAd9cdAUA` + `6yCFruBXyMw`) only covers Varanasi/Deccan Odyssey and Kedarnath/Char Dham.",
            "- Source data comes from Gemini-generated video-analysis JSON (not MarkItDown local captions or human-verified verbatim transcripts).",
            "- Evaluation uses deterministic structural checks plus side-by-side human review evidence; no automated WER/CER or LLM-judge factual guarantee is claimed.",
            "- `vector_db` backend used is documented above (`sqlite_numpy` fallback was used if Windows Application Control blocked ChromaDB's `rpds` DLL).",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(
    base_dir: Path,
    force: bool = False,
    top_k: int = 6,
) -> dict[str, Any]:
    load_dotenv(base_dir / ".env")
    out_json = base_dir / "evaluations" / "rag_vs_baseline.json"
    out_md = base_dir / "reports" / "rag_evaluation_report.md"

    if out_json.exists() and not force:
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        write_evaluation_report(payload, out_md)
        print(
            f"Reused cached evaluation results ({len(payload['results'])} questions) -> reports/rag_evaluation_report.md"
        )
        return payload

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in youtube-rag-poc/.env or environment")

    rag_model = os.environ.get("GEMINI_RAG_MODEL", DEFAULT_RAG_MODEL).strip() or DEFAULT_RAG_MODEL
    emb_model = os.environ.get("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL
    emb_dim = int(os.environ.get("GEMINI_EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM)))

    from google import genai

    client = genai.Client(api_key=api_key)
    store = open_vector_store(base_dir / "vector_db", expected_dim=emb_dim, model_name=emb_model)
    questions = json.loads((base_dir / "evaluations" / "eval_questions.json").read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    for idx, q in enumerate(questions, start=1):
        print(f"[{idx}/{len(questions)}] Evaluating {q['id']}...", flush=True)
        rag_res = answer_with_rag(
            q["question"],
            base_dir,
            client=client,
            store=store,
            top_k=top_k,
            rag_model=rag_model,
            embedding_model=emb_model,
            embedding_dim=emb_dim,
        )
        base_res = answer_without_rag(
            q["question"],
            base_dir,
            client=client,
            rag_model=rag_model,
        )
        metrics = compute_deterministic_metrics(q, rag_res, base_res)
        results.append(
            {
                "question_meta": q,
                "rag": rag_res,
                "baseline": base_res,
                "metrics": metrics,
            }
        )

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rag_model": rag_model,
        "embedding_model": emb_model,
        "embedding_dim": emb_dim,
        "vector_store_backend": store.backend_name,
        "vector_store_path": store.storage_path,
        "top_k": top_k,
        "results": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_evaluation_report(payload, out_md)
    print(
        f"Evaluation complete ({len(results)} questions) -> evaluations/rag_vs_baseline.json & reports/rag_evaluation_report.md"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fixed RAG vs non-RAG evaluation")
    parser.add_argument("--force", action="store_true", help="Re-run even if cached results exist")
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args(argv)
    run_evaluation(Path(__file__).resolve().parent.parent, force=args.force, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
