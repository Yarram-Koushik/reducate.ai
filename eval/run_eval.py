"""Automated 25-question benchmark and controlled ablation runner."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assistant import GroundedAssistant
from src.governance import AuditLogger
from src.llm_client import LocalLLMClient
from src.retriever import HybridRetriever, RetrievalMode

DEFAULT_PDF = ROOT / "data" / "AICTE_BTech_AI_DS_Model_Curriculum.pdf"
QUESTIONS_PATH = ROOT / "eval" / "test_questions.json"
OUT_DIR = ROOT / "deliverables"


def score_answer(item: dict, resp) -> dict:
    """Deterministically score accuracy, citation alignment, and hallucination."""
    category = item["category"]
    ans_low = resp.answer.lower()
    retrieved_pages = [c.chunk.pdf_page for c in resp.citations]
    gold_pages = item["gold_pages"]

    if category == "unanswerable":
        correct = bool(resp.abstained)
        hallucinated = not resp.abstained
        term_recall = 1.0 if correct else 0.0
        retrieval_hit = True
        citation_match = True
    else:
        req = item["required_terms"]
        matched = sum(1 for t in req if t.lower() in ans_low)
        term_recall = round(matched / len(req), 3) if req else 1.0
        correct = (not resp.abstained) and (term_recall >= 0.70)
        retrieval_hit = any(p in retrieved_pages for p in gold_pages)
        citation_match = any(f"page {p}" in ans_low or f"[{p}]" in ans_low for p in gold_pages)
        # Hallucination if answer made up something wrong (failed term recall while answering) or cited wrong facts
        hallucinated = (not resp.abstained) and (term_recall < 0.50)

    return {
        "id": item["id"],
        "category": category,
        "question": item["question"],
        "gold_answer": item["gold_answer"],
        "gold_pages": str(gold_pages),
        "model_answer": resp.answer,
        "retrieved_pages": str(retrieved_pages),
        "abstained": resp.abstained,
        "term_recall": term_recall,
        "correct": correct,
        "hallucinated": hallucinated,
        "retrieval_hit": retrieval_hit,
        "citation_match": citation_match,
        "latency_s": resp.latency_s,
        "retrieval_time_s": resp.retrieval_time_s,
        "generation_time_s": resp.generation_time_s,
        "ollama_ram_mb": resp.ollama_ram_mb,
        "ollama_vram_mb": resp.ollama_vram_mb,
        "app_rss_mb": resp.app_rss_mb,
        "max_dense": round(resp.signals.get("max_dense", 0.0), 4),
        "max_bm25": round(resp.signals.get("max_bm25", 0.0), 3),
    }


def run_config(
    name: str,
    retriever: HybridRetriever,
    llm: LocalLLMClient,
    questions: List[dict],
    mode: RetrievalMode,
    use_confidence_gate: bool,
) -> tuple[pd.DataFrame, dict]:
    """Run all 25 questions under a single configuration and compute summary metrics."""
    assistant = GroundedAssistant(
        retriever=retriever,
        llm=llm,
        audit_logger=AuditLogger(ROOT / "logs" / "eval_audit_lineage.jsonl"),
    )
    rows: List[dict] = []
    for item in questions:
        resp = assistant.ask(
            item["question"],
            top_k=5,
            mode=mode,
            use_confidence_gate=use_confidence_gate,
        )
        row = score_answer(item, resp)
        rows.append(row)
        print(
            f"[{name}] {item['id']} ({item['category']}): "
            f"correct={row['correct']} hall={row['hallucinated']} "
            f"ret_hit={row['retrieval_hit']} lat={row['latency_s']}s"
        )

    df = pd.DataFrame(rows)
    easy_df = df[df["category"] == "easy"]
    hard_df = df[df["category"] == "hard"]
    unans_df = df[df["category"] == "unanswerable"]
    ans_df = df[df["category"] != "unanswerable"]

    summary = {
        "configuration": name,
        "model": llm.model,
        "retrieval_mode": mode,
        "confidence_gate": use_confidence_gate,
        "chunk_size": retriever.doc_stats["chunk_size"],
        "top_k": 5,
        "overall_accuracy_pct": round(float(df["correct"].mean()) * 100, 1),
        "easy_accuracy_pct": round(float(easy_df["correct"].mean()) * 100, 1),
        "hard_accuracy_pct": round(float(hard_df["correct"].mean()) * 100, 1),
        "unanswerable_accuracy_pct": round(float(unans_df["correct"].mean()) * 100, 1),
        "retrieval_hit_rate_pct": round(float(ans_df["retrieval_hit"].mean()) * 100, 1),
        "hallucination_rate_pct": round(float(df["hallucinated"].mean()) * 100, 1),
        "avg_latency_s": round(float(df["latency_s"].mean()), 2),
        "p95_latency_s": round(float(df["latency_s"].quantile(0.95)), 2),
        "avg_ollama_ram_mb": round(float(df["ollama_ram_mb"].mean()), 1),
        "avg_ollama_vram_mb": round(float(df["ollama_vram_mb"].mean()), 1),
        "avg_app_rss_mb": round(float(df["app_rss_mb"].mean()), 1),
    }
    return df, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    retriever = HybridRetriever.from_pdf(DEFAULT_PDF, cache_dir=ROOT / "index")
    llm = LocalLLMClient(model="qwen3.5:2b", temperature=0.0, max_tokens=260, think=False)
    llm.health_check()

    # Warm up the local model once so cold-load isn't conflated with per-query latency
    llm.generate("Reply with OK.", timeout=120)

    # Single-variable ablation: Retrieval Method ONLY (dense vs hybrid), identical model/chunk/prompt/gate
    df_dense, sum_dense = run_config(
        "Baseline (Dense-Only)",
        retriever,
        llm,
        questions,
        mode="dense",
        use_confidence_gate=False,
    )
    df_hybrid, sum_hybrid = run_config(
        "Ablation (Hybrid Dense+BM25+RRF)",
        retriever,
        llm,
        questions,
        mode="hybrid",
        use_confidence_gate=False,
    )
    # Engineering guardrail check: Hybrid + Confidence Gate
    df_gated, sum_gated = run_config(
        "Production (Hybrid + Confidence Gate)",
        retriever,
        llm,
        questions,
        mode="hybrid",
        use_confidence_gate=True,
    )

    df_dense.to_csv(OUT_DIR / "eval_results_dense.csv", index=False)
    df_hybrid.to_csv(OUT_DIR / "eval_results_hybrid.csv", index=False)
    df_gated.to_csv(OUT_DIR / "eval_results_production.csv", index=False)

    summary_payload = {
        "document": retriever.doc_stats,
        "comparison": [sum_dense, sum_hybrid, sum_gated],
    }
    (OUT_DIR / "eval_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print("\n=== SUMMARY COMPARISON ===")
    print(pd.DataFrame([sum_dense, sum_hybrid, sum_gated]).to_string(index=False))


if __name__ == "__main__":
    main()
