"""FastAPI backend serving the Stitch-designed On-Device Campus AI Workstation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import psutil
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.assistant import GroundedAssistant
from src.governance import AuditLogger
from src.llm_client import LocalLLMClient
from src.retriever import HybridRetriever

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_PDF = BASE_DIR / "data" / "AICTE_BTech_AI_DS_Model_Curriculum.pdf"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
DELIV_DIR = BASE_DIR / "deliverables"
FIG_DIR = DELIV_DIR / "figures"

app = FastAPI(title="On-Device Campus AI Assistant", version="1.0.0")
if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")

_STATE: dict = {
    "pdf_path": str(DEFAULT_PDF),
    "retriever": None,
}


def get_retriever(pdf_path: str | None = None) -> HybridRetriever:
    target = pdf_path or _STATE["pdf_path"]
    if _STATE["retriever"] is None or _STATE["pdf_path"] != target:
        _STATE["retriever"] = HybridRetriever.from_pdf(target, cache_dir=BASE_DIR / "index")
        _STATE["pdf_path"] = target
    return _STATE["retriever"]


class AskRequest(BaseModel):
    question: str
    model: str = "qwen3.5:2b"
    mode: Literal["dense", "hybrid", "bm25"] = "dense"
    top_k: int = 5
    use_gate: bool = True


def _hardware_snapshot(model: str = "qwen3.5:2b") -> dict:
    vm = psutil.virtual_memory()
    llm = LocalLLMClient(model=model)
    ollama_ram_mb, ollama_vram_mb, app_rss_mb = llm.get_memory_snapshot()
    ollama_ok = False
    models: list[str] = []
    try:
        health = llm.health_check()
        ollama_ok = True
        models = health.get("models", [])
    except Exception:
        pass
    return {
        "ollama_reachable": ollama_ok,
        "models": models,
        "ollama_ram_mb": ollama_ram_mb,
        "ollama_vram_mb": ollama_vram_mb,
        "app_rss_mb": app_rss_mb,
        "sys_ram_used_gb": round(vm.used / (1024**3), 2),
        "sys_ram_total_gb": round(vm.total / (1024**3), 2),
        "sys_ram_pct": round(vm.percent, 1),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="UI bundle missing")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def status() -> dict:
    retriever = get_retriever()
    return {
        "document": retriever.doc_stats,
        "hardware": _hardware_snapshot(),
    }


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / Path(file.filename).name
    dest.write_bytes(await file.read())
    retriever = get_retriever(str(dest))
    return {"document": retriever.doc_stats}


@app.post("/api/ask")
def ask_question(req: AskRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    retriever = get_retriever()
    llm = LocalLLMClient(model=req.model)
    try:
        llm.health_check()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Local Ollama unreachable: {exc}") from exc

    assistant = GroundedAssistant(
        retriever=retriever,
        llm=llm,
        audit_logger=AuditLogger(BASE_DIR / "logs" / "audit_lineage.jsonl"),
    )
    resp = assistant.ask(
        req.question.strip(),
        top_k=max(1, min(req.top_k, 10)),
        mode=req.mode,
        use_confidence_gate=req.use_gate,
    )

    hw = _hardware_snapshot(req.model)
    return {
        "question": resp.question,
        "answer": resp.answer,
        "abstained": resp.abstained,
        "mode": resp.retrieval_mode,
        "model": req.model,
        "latency_s": resp.latency_s,
        "retrieval_time_s": resp.retrieval_time_s,
        "generation_time_s": resp.generation_time_s,
        "ollama_ram_mb": resp.ollama_ram_mb,
        "ollama_vram_mb": resp.ollama_vram_mb,
        "app_rss_mb": resp.app_rss_mb,
        "signals": resp.signals,
        "hardware": hw,
        "citations": [
            {
                "rank": item.rank,
                "chunk_id": item.chunk.chunk_id,
                "pdf_page": item.chunk.pdf_page,
                "printed_page": item.chunk.printed_page,
                "section": item.chunk.section,
                "score": round(item.score, 4),
                "dense_score": round(item.dense_score, 3),
                "bm25_score": round(item.bm25_score, 2),
                "text": item.chunk.text,
            }
            for item in resp.citations
        ],
    }


@app.get("/api/evaluation")
def evaluation() -> dict:
    import json

    summary_file = DELIV_DIR / "eval_summary.json"
    dense_csv = DELIV_DIR / "eval_results_dense.csv"
    hybrid_csv = DELIV_DIR / "eval_results_hybrid.csv"
    if not summary_file.exists():
        return {"available": False}
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    dense_rows = pd.read_csv(dense_csv).fillna("").to_dict(orient="records") if dense_csv.exists() else []
    hybrid_rows = pd.read_csv(hybrid_csv).fillna("").to_dict(orient="records") if hybrid_csv.exists() else []
    return {
        "available": True,
        "summary": summary,
        "dense_rows": dense_rows,
        "hybrid_rows": hybrid_rows,
    }


@app.get("/api/universities")
def universities() -> dict:
    csv_path = DELIV_DIR / "universities_25_scored.csv"
    if not csv_path.exists():
        return {"available": False, "rows": []}
    rows = pd.read_csv(csv_path).fillna("").to_dict(orient="records")
    return {"available": True, "rows": rows}


@app.get("/api/audit")
def audit_log() -> dict:
    records = AuditLogger(BASE_DIR / "logs" / "audit_lineage.jsonl").read_recent(limit=50)
    return {"records": records}


if __name__ == "__main__":
    print("Starting On-Device Campus AI Workstation on http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
