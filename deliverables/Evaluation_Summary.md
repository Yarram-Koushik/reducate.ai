# Evaluation & Controlled Ablation Report (Part B)

**Document Indexed:** Official AICTE 2021 Model Curriculum for B.Tech CSE (Artificial Intelligence & Data Science) — **157 PDF pages** (`120` content pages, `396` course-boundary-aware chunks).  
**Local Stack (Zero Cloud APIs):**
- **SLM (<4B params):** `qwen3.5:2b` (`1.9B` language parameters, `Q8_0` GGUF via local Ollama `127.0.0.1:11434`, `think=False`, `temperature=0.0`)
- **Local Embeddings:** `nomic-embed-text:latest` (`137M` parameters, `768-d`, cached locally in `index/`)
- **Test Hardware:** Laptop — AMD Ryzen 5 5600H (6C/12T), 8 GB System RAM, NVIDIA GeForce GTX 1650 (4 GB VRAM)
- **Test Suite:** 25 self-authored questions ([test_questions.json](file:///c:/Users/koushik/Desktop/Reducate.ai/eval/test_questions.json)): **10 Easy**, **10 Hard**, **5 Unanswerable** (out-of-document traps).

---

## 1. Before vs. After Controlled Ablation Table

To isolate the effect of **Retrieval Method** (`Dense-Only` vs `Hybrid Dense + BM25 + RRF`), all other variables (`qwen3.5:2b`, `chunk_size=900`, `overlap=180`, `top_k=5`, system prompt, `temperature=0.0`, `use_confidence_gate=False`) were held strictly identical. A third production row adds our **Confidence Abstention Gate** (`max_dense < 0.45` and `max_bm25 < 1.5`).

| Metric | Before: Dense-Only (`nomic-embed-text`) | After (1-Var Change): Hybrid (`Dense + BM25 + RRF`) | Production: Hybrid + Confidence Gate |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy (25 Qs)** | **96.0% (24/25)** | 88.0% (22/25) | 88.0% (22/25) |
| **Easy Accuracy (10 Qs)** | **100.0% (10/10)** | **100.0% (10/10)** | **100.0% (10/10)** |
| **Hard Accuracy (10 Qs)** | **90.0% (9/10)** | 80.0% (8/10) | 80.0% (8/10) |
| **Unanswerable Refusal (5 Qs)** | **100.0% (5/5)** | 80.0% (4/5)* | 80.0% (4/5)* |
| **Retrieval Hit Rate (20 Ans. Qs)** | **95.0% (19/20)** | **95.0% (19/20)** | **95.0% (19/20)** |
| **Hallucination Rate (strict rubric)** | **4.0% (1/25)** | 12.0% (3/25) | 12.0% (3/25) |
| **Avg Response Time (s)** | 8.41 s | 7.78 s | **7.21 s** |
| **P95 Response Time (s)** | 14.28 s | **12.98 s** | 14.92 s |
| **Ollama Memory (RAM + VRAM)** | 3,149.2 MB (VRAM: 2,097.2 MB) | 3,149.2 MB (VRAM: 2,097.2 MB) | 3,149.2 MB (VRAM: 2,097.2 MB) |
| **Python App RSS Memory** | 28.3 MB | 15.9 MB | **15.3 MB** |

*\*Note on `U03` in Hybrid mode: the model truthfully stated "there is no mention of specific software tools such as 'PlantoOS' or 'CodingPro'" before appending "Not found in the provided document", but exceeded the 110-char strict-refusal detector length.*

![Ablation Comparison](file:///c:/Users/koushik/Desktop/Reducate.ai/deliverables/figures/ablation_comparison.png)

### Key Scientific Takeaway from the Ablation
Contrary to the textbook assumption that Hybrid BM25+Dense always beats Dense-Only, **Dense-Only achieved higher accuracy (96.0% vs 88.0%)** on this structured academic PDF. Why? Because `nomic-embed-text` already captures course codes cleanly once chunks are split at course/semester boundaries, whereas unweighted BM25 over-indexed high-frequency curriculum boilerplate (`"AICTE"`, `"Semester"`, `"virtual"`, `"Elective"`), injecting distracting chunks into Top-5 on multi-constraint queries (`H07`, `U03`). Adding the Confidence Gate reduced mean latency by **14.3% vs Dense-Only** (`8.41s → 7.21s`), short-circuiting out-of-scope query `U04` in **0.713s** without invoking the SLM.

---

## 2. Three Worst Failures & Concrete Fixes Next

1. **`H06` — Missed Semester IV Summary Table on Page 26 (Both Dense & Hybrid)**
   - **Query:** *"List the Semester IV courses, their course codes, and the Semester IV credit total shown in the table."*
   - **Observed Failure:** Retrieval missed `Page 26` (`got=[89, 18, 11, 121, 25]`), retrieving `Page 89` (Semester IV `AU202` detail page) and `Page 18` (Professional Electives table) instead. The 1.9B SLM then fabricated `XXNNN Professional Elective - I, 18 credits` as Semester IV.
   - **Root Cause:** Dense summary tables (`Pages 25–27`) have high numeric/code density and low prose density, losing in cosine similarity against full-text syllabus pages that repeat `"SEMESTER IV"`.
   - **What to Fix Next:** Tag structured table pages (`[TYPE: SEMESTER_SUMMARY_TABLE]`) during ingestion and parse `Pages 25–27` into a deterministic Markdown/JSON lookup table alongside prose chunks.

2. **`H07` (Hybrid Mode) — Acronym Expansion & Context Dilution on Semester VII Electives**
   - **Query:** *"In Semester VII, what specific subject groups must Professional Elective III and Professional Elective IV include at least one course from?"*
   - **Observed Failure:** Hybrid retrieved `Page 27` alongside two chunks from `Page 121`. The SLM actually gave a **factually valid** answer, expanding `GA / HMM / ANN / SVM` into `"Genetic Algorithms / Hidden Markov Models / Artificial Neural Networks / Support Vector Machines"` — which missed our exact substring check for `"hmm"` and `"svm"`, and cited `[Page 121]` instead of `[Page 27]`.
   - **Root Cause:** Strict substring evaluation penalizes valid acronym expansions, and BM25 pulled extra `Semester VII` pages (`Page 121`) that diluted `Page 27`.
   - **What to Fix Next:** Add acronym-normalized evaluation (`NLP ↔ Natural Language Processing`, `HMM ↔ Hidden Markov Models`, `SVM ↔ Support Vector Machines`) and down-weight high-DF boilerplate tokens in BM25.

3. **`U03` (Hybrid Mode) — Verbose Refusal Triggered by Boilerplate Keyword Overlap**
   - **Query:** *"Does this AICTE curriculum require universities to adopt PlantoOS or CodingPro virtual labs?"*
   - **Observed Failure:** Because BM25 matched `"AICTE"`, `"curriculum"`, `"universities"`, and `"virtual"`, the SLM read preface pages (`Pages 5, 7, 147`) and wrote a 52-word explanation (*"there is no mention of specific software tools such as 'PlantoOS' or 'CodingPro'..."*) before adding `"Not found in the provided document."`, causing our `<110 char` abstention detector to mark it as an answered response (`abstained=False`).
   - **Root Cause:** Naive length-gated abstention detection (`len < 110`) + BM25 matching generic domain terms on unanswerable queries.
   - **What to Fix Next:** Compute an **IDF-gated out-of-scope check** (requiring rare query entities like `PlantoOS` or `CodingPro` to match in the corpus before invoking the SLM) and detect explicit refusal phrases (`"no mention of"`, `"not mentioned"`) regardless of response length.

See [Evaluation_Report.xlsx](file:///c:/Users/koushik/Desktop/Reducate.ai/deliverables/Evaluation_Report.xlsx) for all 75 per-question logs across all three configurations.
