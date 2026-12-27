"""Medhara-inspired local execution lineage and privacy audit logger."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List


class AuditLogger:
    """Appends immutable local JSONL lineage records with zero external network calls."""

    def __init__(self, log_path: str | Path = "logs/audit_lineage.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        question: str,
        retrieval_mode: str,
        model: str,
        decision: str,
        citations: List[dict],
        latency_s: float,
        ollama_ram_mb: float,
        ollama_vram_mb: float,
        signals: dict,
    ) -> dict:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "query_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest()[:16],
            "question_preview": question[:120],
            "retrieval_mode": retrieval_mode,
            "model": model,
            "decision": decision,
            "citations": citations,
            "signals": signals,
            "latency_s": latency_s,
            "ollama_ram_mb": ollama_ram_mb,
            "ollama_vram_mb": ollama_vram_mb,
            "cloud_egress_bytes": 0,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def read_recent(self, limit: int = 20) -> List[dict]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines[-limit:] if line.strip()]
        return list(reversed(records))
