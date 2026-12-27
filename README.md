# On-Device Campus AI Assistant (`Reducate.ai` / `Planto.ai` Assignment 1)

A **100% local, zero-cloud** Retrieval-Augmented Generation (RAG) assistant that indexes and answers questions over the **157-page official AICTE Model Curriculum for B.Tech in CSE (Artificial Intelligence & Data Science)** — running completely offline on consumer laptop hardware using an open-source **<4B parameter Small Language Model** (`qwen3.5:2b`, 1.9B language parameters) and local embeddings (`nomic-embed-text`) via **Ollama**.

Every answer cites verifiable **PDF page numbers, section titles, and verbatim passages**, enforces **confidence-gated abstention** to curb hallucinations, and records a **Medhara-inspired local execution lineage log** (`0 bytes` cloud egress).

---

## Quickstart (Run Locally in Under 5 Minutes)

### 1. Prerequisites
- **Python 3.10+**
- **Ollama** installed and running locally (`ollama serve`)
- Pull the two open-source local models (Apache 2.0):
  ```bash
  ollama pull qwen3.5:2b
  ollama pull nomic-embed-text
  ```

### 2. Install Python Dependencies
```bash
git clone https://github.com/Yarram-Koushik/reducate.ai.git
cd reducate.ai
pip install -r requirements.txt
```

### 3. Build / Verify Local Index & Run Unit Tests
```bash
pytest -v
python cli.py --index-only
```
*(First-time indexing of all 157 pages caches embeddings to `index/`; subsequent startups take <1 second.)*

### 4. Launch the Assistant (Workstation UI, Streamlit, or CLI)
**Flagship Stitch-Designed Workstation UI (FastAPI, 100% offline-ready):**
```bash
python web_app.py
# Open http://127.0.0.1:8000 in your browser
```
**Alternative Streamlit UI:**
```bash
streamlit run app.py
```
**Single Query or Interactive CLI:**
```bash
python cli.py --query "What are the 5 courses under Basic Science Courses [BS] and their credits?"
python cli.py
```

---

## Architecture

```text
[Local PDF (157 pp.)]
        │
        ▼ (pypdf + Course-Boundary-Aware Chunker -> 120 content pages)
[Local Disk Index: index/]
   ├── Dense Vectors: Ollama nomic-embed-text (768-d, L2-normalized)
   └── Sparse Index:  Okapi BM25 (preserves course codes e.g. PC208, BS104)
        │
        ▼ (Reciprocal Rank Fusion: 1/(60+rank_dense) + 1/(60+rank_bm25))
[Top-K Cited Passages + Confidence Gate]
        │
        ├── Low Dense & BM25 Signal ──► Fast Abstention ("Not found in the provided document.")
        │
        ▼
[Local SLM: qwen3.5:2b via 127.0.0.1:11434 (think=False, temp=0.0)]
        │
        ▼
[Grounded Answer + Page Citations + Offline JSONL Audit Lineage (logs/)]
```

### Key Engineering Decisions
1. **Localhost-Only Enforcement (`validate_local_endpoint`):** Rejects any non-loopback endpoint so institutional documents never leave the device (`0 bytes` cloud egress).
2. **Table-Safe PDF Parsing (`pypdf` vs `pdfplumber`):** Empirical testing showed `pdfplumber` interleaved overlapping bordered table cells on AICTE credit tables (e.g., `TSpOoTrAtsL`), whereas `pypdf` preserved clean row reading order.
3. **Course-Boundary-Aware Chunking (`_split_at_course_boundaries`):** Prevents mid-page course transitions (e.g., `PC208` textbooks above `PC210` header on Page 96) from inheriting the wrong course tag.
4. **Hybrid RRF Retrieval (`src/retriever.py`):** Fuses semantic dense retrieval with exact-token Okapi BM25 so alphanumeric course codes (`PC208`, `BS104`, `AU101`, `127105018`) are never lost.

---

## Project Structure

```text
├── app.py                              # Streamlit UI (Ask & Cite, Eval, Universities, Audit Log)
├── cli.py                              # CLI for indexing, single-shot Q&A, and interactive chat
├── requirements.txt
├── data/
│   └── AICTE_BTech_AI_DS_Model_Curriculum.pdf   # 157-page official AICTE B.Tech AI & DS PDF
├── src/
│   ├── pdf_loader.py                   # Course-boundary-aware PDF loader & chunker
│   ├── retriever.py                    # Local nomic-embed-text + BM25 + RRF retriever
│   ├── llm_client.py                   # Loopback-only Ollama SLM client + RAM/VRAM telemetry
│   ├── governance.py                   # Medhara-style local JSONL audit & lineage logger
│   └── assistant.py                    # End-to-end grounded RAG + abstention pipeline
├── eval/
│   ├── test_questions.json             # 25 curated questions (10 easy, 10 hard, 5 unanswerable)
│   └── run_eval.py                     # Automated benchmark + single-variable ablation runner
├── data_analysis/
│   └── build_university_scoring.py     # 25 private Indian universities scoring & chart builder
├── tests/
│   └── test_pipeline.py                # Pytest unit tests
└── deliverables/                       # Excel reports, markdown analyses, charts, pitch & notes
```

---

## Measured Benchmark Results (25 Self-Authored Questions)

Evaluated locally on an **AMD Ryzen 5 5600H / 8 GB RAM / GTX 1650 (4 GB VRAM)** laptop over the 157-page AICTE B.Tech AI & DS curriculum using **`qwen3.5:2b` (`1.9B` params, `Q8_0`)** and **`nomic-embed-text:latest` (`137M` params)**:

| Configuration | Accuracy | Easy (10) | Hard (10) | Unanswerable (5) | Hallucination Rate | Avg Latency | Ollama RAM (VRAM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense-Only** (`nomic-embed-text`) | **96.0%** | **100%** | **90%** | **100%** | **4.0%** | 8.41 s | 3,149 MB (2,097 MB) |
| **Hybrid (`Dense + BM25 + RRF`)** *(1-var ablation)* | 88.0% | 100% | 80% | 80% | 12.0% | 7.78 s | 3,149 MB (2,097 MB) |
| **Hybrid + Confidence Gate** | 88.0% | 100% | 80% | 80% | 12.0% | **7.21 s** | 3,149 MB (2,097 MB) |

*Key finding:* Once chunks are split at course/semester boundaries, `Dense-Only` outperformed unweighted `Hybrid RRF` (`96%` vs `88%`) because BM25 over-matched high-frequency boilerplate (`AICTE`, `Semester`, `virtual`) on multi-constraint queries (`H07`, `U03`). Adding the confidence gate cut mean latency to `7.21 s` (`0.71 s` on out-of-scope `U04`).

---

## Reproducing Benchmarks & University Scoring
```bash
python -u eval/run_eval.py
python data_analysis/build_university_scoring.py
```
See [Evaluation_Summary.md](deliverables/Evaluation_Summary.md), [Evaluation_Report.xlsx](deliverables/Evaluation_Report.xlsx), [University_Scoring_Sheet.xlsx](deliverables/University_Scoring_Sheet.xlsx), and [University_Analysis.md](deliverables/University_Analysis.md) for full results.
