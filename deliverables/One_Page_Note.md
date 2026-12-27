# One-Page Note: Tools, Time Spent & Week-1 Plan at Reducate.ai / Planto.ai

---

## 1. Tools Used & Where (Transparency Declaration)
- **Local Inference & Embeddings (100% Offline):** `Ollama` running `qwen3.5:2b` (`1.9B` language params, `Q8_0`, Apache 2.0) and `nomic-embed-text:latest` (`137M` params) on `127.0.0.1:11434`. Zero paid APIs or cloud LLMs used.
- **Python Stack:** `pypdf` (PDF parsing after empirically verifying `pdfplumber` interleaved AICTE bordered table cells), `numpy` & pure-Python Okapi `BM25Index`, `psutil` (RAM/VRAM telemetry), `fastapi` / `uvicorn` + `streamlit` (UI), `pandas`/`openpyxl`/`matplotlib` (benchmark reports & university scoring), `pytest` (unit testing).
- **AI Coding Assistance:** Used Antigravity / Gemini for scaffolding boilerplate UI/Excel export code, drafting unit-test templates, and formatting markdown deliverables. All architecture decisions, PDF table diagnostics, 25 ground-truth QA pairs, benchmark runs, failure diagnoses, and university scoring logic were executed and verified directly on my local machine.

---

## 2. Honest Time Breakdown (~9.5 Hours Total)
| Phase | Time | Key Output |
| :--- | :---: | :--- |
| Product & Domain Research | 1.5 hrs | Studied `reducate.ai`, `codingpro.online`, `planto.ai` (Medhara/Vani/CoE); selected 157-page AICTE AI & DS PDF. |
| RAG Pipeline & UI Engineering | 3.0 hrs | Built `src/` modules (`pdf_loader`, `retriever`, `llm_client`, `governance`, `assistant`), `web_app.py`, `static/index.html`, `app.py`, `cli.py`, and 10 `pytest` unit tests. |
| Benchmarking & Failure Diagnosis | 2.5 hrs | Authored 25 QA pairs; diagnosed mid-page course/semester boundary leakage; ran 75-query ablation (`96.0%` Dense vs `88.0%` Hybrid). |
| University Scoring & Pitch Prep | 2.5 hrs | Verified public NAAC/NIRF/tuition/state-whitespace data for 25 private Indian universities; built Excel sheets, charts, and 3-min demo pitch. |

---

## 3. What I Would Build in Week One with Reducate.ai / Planto.ai
After studying **CodingPro's AI-Enabled Campus** (`codingpro.online`) and **PlantoOS / Medhara / University CoE** (`planto.ai`), here is what I would ship in Week 1:

1. **Days 1–2 — Table-Structured Academic RAG ("Bodhi Local"):**  
   Fix the exact failure discovered in `H06`: pair `pypdf` prose chunking with a structured JSON/Markdown table extractor for university syllabi, credit matrices, and exam regulations so CodingPro's AI Tutor answers multi-column semester/credit queries with **100% deterministic accuracy** at **₹0/query** on campus HP laptops/workstations.
2. **Days 3–4 — Medhara-Compatible Local Telemetry & Audit Collector:**  
   Extend `src/governance.py` from local JSONL logs into a lightweight campus telemetry schema tracking **citation provenance, abstention rate, p95 latency, and VRAM budget** across student lab machines—giving Deans and CTOs verifiable proof of zero data egress and hallucination control.
3. **Day 5 — Automated Campus Evaluation Harness (`25 → 200+` Golden QA):**  
   Turn `eval/run_eval.py` into a reusable CI benchmark for every new partner university onboarding onto CodingPro (e.g., testing `<4B` models like `Qwen 3.5 2B`, `Llama 3.2 1B/3B`, `Gemma 3 1B` against each partner university's specific B.Tech/BCA syllabus before Day-1 student rollout).
