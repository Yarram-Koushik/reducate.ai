"""End-to-end grounded RAG assistant with page citations and abstention guardrails."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

from src.governance import AuditLogger
from src.llm_client import LocalLLMClient
from src.retriever import HybridRetriever, RetrievalMode, RetrievedChunk

ABSTENTION_TEXT = "Not found in the provided document."

STRICT_SYSTEM_PROMPT = """You are an on-device academic curriculum assistant.
Answer the user's question directly, cleanly, and concisely using ONLY the provided document excerpts.
Rules:
1. Extract and state all relevant facts, course codes, credits, or textbook names in clear prose or bullet points.
2. Cite the PDF page number inline like [Page 15] without referring to "Excerpt 1" or "Excerpt 2".
3. Do NOT invent or guess information from outside the excerpts.
4. Only if the excerpts genuinely do not contain the answer at all, reply with: Not found in the provided document."""


@dataclass
class AssistantResponse:
    """Structured answer, citations, confidence signals, and telemetry."""

    question: str
    answer: str
    abstained: bool
    citations: List[RetrievedChunk]
    retrieval_mode: RetrievalMode
    latency_s: float
    retrieval_time_s: float
    generation_time_s: float
    ollama_ram_mb: float
    ollama_vram_mb: float
    app_rss_mb: float
    signals: dict


def build_prompt(question: str, retrieved: List[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit page numbers and sections."""
    blocks = []
    for item in retrieved:
        c = item.chunk
        printed = f" | Printed p.{c.printed_page}" if c.printed_page else ""
        blocks.append(
            f"--- EXCERPT {item.rank} [Page {c.pdf_page}{printed} | Section: {c.section}] ---\n{c.text}"
        )
    context = "\n\n".join(blocks)
    return (
        f"DOCUMENT EXCERPTS:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER (use only the excerpts above and cite [Page X]; if absent, reply 'Not found in the provided document.'):"
    )


class GroundedAssistant:
    """On-device PDF Q&A assistant combining local retrieval, SLM generation, and audit logging."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LocalLLMClient,
        audit_logger: Optional[AuditLogger] = None,
        min_dense_threshold: float = 0.45,
        min_bm25_threshold: float = 1.5,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.audit_logger = audit_logger
        self.min_dense_threshold = min_dense_threshold
        self.min_bm25_threshold = min_bm25_threshold

    def ask(
        self,
        question: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        use_confidence_gate: bool = True,
    ) -> AssistantResponse:
        t_start = time.perf_counter()
        t_ret0 = time.perf_counter()
        retrieved, signals = self.retriever.retrieve(query=question, top_k=top_k, mode=mode)
        retrieval_time_s = round(time.perf_counter() - t_ret0, 3)

        # Gate obvious out-of-domain queries when both dense and lexical signals are weak
        low_signal = (
            use_confidence_gate
            and mode != "bm25"
            and signals["max_dense"] < self.min_dense_threshold
            and signals["max_bm25"] < self.min_bm25_threshold
        )

        if low_signal or not retrieved:
            ram_mb, vram_mb, rss_mb = self.llm.get_memory_snapshot()
            total_s = round(time.perf_counter() - t_start, 3)
            resp = AssistantResponse(
                question=question,
                answer=ABSTENTION_TEXT,
                abstained=True,
                citations=retrieved,
                retrieval_mode=mode,
                latency_s=total_s,
                retrieval_time_s=retrieval_time_s,
                generation_time_s=0.0,
                ollama_ram_mb=ram_mb,
                ollama_vram_mb=vram_mb,
                app_rss_mb=rss_mb,
                signals=signals,
            )
        else:
            prompt = build_prompt(question, retrieved)
            gen = self.llm.generate(prompt=prompt, system=STRICT_SYSTEM_PROMPT)
            clean_ans = gen.text.strip().lower()
            abstained = clean_ans.startswith("not found in the provided document") or (
                len(clean_ans) < 110 and "not found in the provided document" in clean_ans
            )
            total_s = round(time.perf_counter() - t_start, 3)
            resp = AssistantResponse(
                question=question,
                answer=gen.text,
                abstained=abstained,
                citations=retrieved,
                retrieval_mode=mode,
                latency_s=total_s,
                retrieval_time_s=retrieval_time_s,
                generation_time_s=gen.wall_time_s,
                ollama_ram_mb=gen.ollama_ram_mb,
                ollama_vram_mb=gen.ollama_vram_mb,
                app_rss_mb=gen.app_rss_mb,
                signals=signals,
            )

        if self.audit_logger:
            self.audit_logger.record(
                question=question,
                retrieval_mode=mode,
                model=self.llm.model,
                decision="ABSTAINED" if resp.abstained else "ANSWERED",
                citations=[
                    {
                        "pdf_page": c.chunk.pdf_page,
                        "chunk_id": c.chunk.chunk_id,
                        "section": c.chunk.section,
                        "score": round(c.score, 4),
                    }
                    for c in resp.citations
                ],
                latency_s=resp.latency_s,
                ollama_ram_mb=resp.ollama_ram_mb,
                ollama_vram_mb=resp.ollama_vram_mb,
                signals=signals,
            )
        return resp
