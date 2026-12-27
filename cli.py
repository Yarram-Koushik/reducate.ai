"""Command-line interface for the on-device grounded curriculum assistant."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.assistant import GroundedAssistant
from src.governance import AuditLogger
from src.llm_client import LocalLLMClient
from src.retriever import HybridRetriever

DEFAULT_PDF = Path("data/AICTE_BTech_AI_DS_Model_Curriculum.pdf")


def print_response(resp) -> None:
    print("\n" + "=" * 72)
    print(f"ANSWER ({'ABSTAINED' if resp.abstained else 'GROUNDED'} | mode={resp.retrieval_mode}):")
    print(resp.answer)
    print("-" * 72)
    print(
        f"Telemetry: total={resp.latency_s}s (retrieval={resp.retrieval_time_s}s, "
        f"gen={resp.generation_time_s}s) | Ollama RAM={resp.ollama_ram_mb} MB "
        f"(VRAM={resp.ollama_vram_mb} MB) | App RSS={resp.app_rss_mb} MB"
    )
    print("Sources Used:")
    for item in resp.citations:
        c = item.chunk
        snippet = c.text.replace("\n", " ")[:220]
        print(
            f"  [{item.rank}] Page {c.pdf_page} (Section: {c.section}) "
            f"[score={item.score:.4f}, dense={item.dense_score:.3f}, bm25={item.bm25_score:.2f}]"
        )
        print(f"      \"{snippet}...\"")
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="On-device Grounded AI Curriculum Assistant")
    parser.add_argument("--pdf", type=str, default=str(DEFAULT_PDF), help="Path to local PDF")
    parser.add_argument("--model", type=str, default="qwen3.5:2b", help="Local Ollama SLM (<4B)")
    parser.add_argument("--mode", choices=["dense", "hybrid", "bm25"], default="dense")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query", type=str, default=None, help="Single question to answer")
    parser.add_argument("--index-only", action="store_true", help="Build/verify local index and exit")
    args = parser.parse_args()

    print(f"Loading local index for {args.pdf} ...")
    retriever = HybridRetriever.from_pdf(
        args.pdf,
        progress_callback=lambda cur, tot: print(f"  Embedded {cur}/{tot} chunks", flush=True),
    )
    stats = retriever.doc_stats
    print(
        f"Ready: {stats['total_pages']} pages ({stats['content_pages']} content pages), "
        f"{stats['total_chunks']} chunks | cached={stats.get('loaded_from_cache')}"
    )
    if args.index_only:
        return

    llm = LocalLLMClient(model=args.model)
    llm.health_check()
    assistant = GroundedAssistant(retriever=retriever, llm=llm, audit_logger=AuditLogger())

    if args.query:
        resp = assistant.ask(args.query, top_k=args.top_k, mode=args.mode)
        print_response(resp)
        return

    print("Interactive On-Device Q&A (type 'exit' to quit):")
    while True:
        try:
            q = input("Ask > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        resp = assistant.ask(q, top_k=args.top_k, mode=args.mode)
        print_response(resp)


if __name__ == "__main__":
    main()
