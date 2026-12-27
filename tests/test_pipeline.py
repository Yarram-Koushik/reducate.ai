"""Unit tests for PDF loading, BM25/RRF retrieval, local-only enforcement, and abstention."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.assistant import ABSTENTION_TEXT, GroundedAssistant, build_prompt
from src.llm_client import LocalLLMClient, validate_local_endpoint
from src.pdf_loader import TextChunk, clean_page_text, load_and_chunk_pdf, split_text
from src.retriever import BM25Index, HybridRetriever, tokenize


def test_clean_page_text_strips_header_and_printed_page():
    raw = (
        "AICTE Model Curriculum for UG Degree Course in Computer Science and Engineering "
        "(Artificial Intelligence and Data Science (AI&DS))\n"
        "14\n"
        "GENERAL COURSE STRUCTURE\n"
        "Total credits proposed is 163."
    )
    cleaned, printed = clean_page_text(raw)
    assert "AICTE Model Curriculum" not in cleaned
    assert printed == "14"
    assert "Total credits proposed is 163." in cleaned


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(120))
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 210 for c in chunks)
    # Every chunk after the first must start on a complete word ("word...")
    assert all(c.startswith("word") for c in chunks)


def test_clean_page_text_merges_orphan_list_numbers():
    raw = "Rules\n3.\nPut everything in one folder.\n4.\nRecord a short video."
    cleaned, _ = clean_page_text(raw)
    assert "3. Put everything in one folder." in cleaned
    assert "4. Record a short video." in cleaned


def test_tokenize_preserves_course_codes():
    toks = tokenize("What are the credits for PC208 and BS104?")
    assert "pc208" in toks
    assert "bs104" in toks


def test_bm25_ranks_exact_course_code_highest():
    corpus = [
        "Introduction to Artificial Intelligence PC202 has 3 credits.",
        "Machine Learning PC208 covers supervised and unsupervised methods.",
        "Sports and Yoga AU101 is a mandatory audit course.",
    ]
    bm25 = BM25Index(corpus)
    scores = bm25.score_all("What does PC208 cover?")
    assert int(np.argmax(scores)) == 1


def test_validate_local_endpoint_blocks_cloud():
    assert validate_local_endpoint("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_local_endpoint("http://localhost:11434") == "http://localhost:11434"
    with pytest.raises(ValueError):
        validate_local_endpoint("https://api.openai.com/v1")


def test_hybrid_retriever_rrf_combines_dense_and_bm25(monkeypatch):
    chunks = [
        TextChunk("c1", "doc.pdf", 10, "9", "Sem IV", "Machine Learning PC208 syllabus and textbooks."),
        TextChunk("c2", "doc.pdf", 20, "19", "Sem V", "Applied AI PC305 speech and video analytics."),
        TextChunk("c3", "doc.pdf", 30, "29", "Sem VI", "Computer Networks PC306 TCP IP routing."),
    ]
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    retriever = HybridRetriever(chunks, embs, {"total_pages": 30})
    monkeypatch.setattr("src.retriever.embed_text_ollama", lambda *a, **k: np.array([0.9, 0.1, 0.0], dtype=np.float32))
    results, signals = retriever.retrieve("PC208 machine learning", top_k=2, mode="hybrid")
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].chunk.pdf_page == 10
    assert signals["max_dense"] > 0.8


def test_abstention_gate_skips_llm_on_low_signal(monkeypatch):
    chunks = [TextChunk("c1", "doc.pdf", 15, "14", "Structure", "Total credits 163 across 8 semesters.")]
    embs = np.array([[1.0, 0.0]], dtype=np.float32)
    retriever = HybridRetriever(chunks, embs, {"total_pages": 15})
    monkeypatch.setattr("src.retriever.embed_text_ollama", lambda *a, **k: np.array([0.0, 1.0], dtype=np.float32))

    llm = LocalLLMClient(model="qwen3.5:2b")
    called = {"count": 0}
    monkeypatch.setattr(llm, "generate", lambda *a, **k: called.__setitem__("count", 1))
    monkeypatch.setattr(llm, "get_memory_snapshot", lambda: (2800.0, 1700.0, 80.0))

    assistant = GroundedAssistant(retriever, llm, min_dense_threshold=0.45, min_bm25_threshold=1.5)
    resp = assistant.ask("What is the hostel fee at VIT Vellore?", mode="hybrid", use_confidence_gate=True)
    assert resp.abstained is True
    assert resp.answer == ABSTENTION_TEXT
    assert called["count"] == 0


def test_pdf_loader_parses_official_curriculum():
    pdf_path = Path("data/AICTE_BTech_AI_DS_Model_Curriculum.pdf")
    if not pdf_path.exists():
        pytest.skip("Curriculum PDF not present")
    chunks, stats = load_and_chunk_pdf(pdf_path)
    assert stats["total_pages"] == 157
    assert stats["content_pages"] >= 100
    assert len(chunks) > 200
    prompt = build_prompt("Test question", [])
    assert "QUESTION: Test question" in prompt


def test_fastapi_workstation_routes():
    from fastapi.testclient import TestClient
    import web_app

    client = TestClient(web_app.app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Campus AI Workstation" in r_home.text

    r_eval = client.get("/api/evaluation")
    assert r_eval.status_code == 200

    r_univ = client.get("/api/universities")
    assert r_univ.status_code == 200
    assert len(r_univ.json()["rows"]) == 25
