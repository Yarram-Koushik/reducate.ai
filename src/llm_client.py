"""Strictly local Ollama LLM client with hardware memory & latency telemetry."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import psutil
import requests

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_local_endpoint(base_url: str) -> str:
    """Enforce zero cloud egress: only loopback Ollama endpoints are permitted."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host not in _LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-local LLM endpoint '{base_url}'. On-device mode permits localhost only."
        )
    return base_url.rstrip("/")


@dataclass
class GenerationResult:
    """Model response plus latency and memory usage telemetry."""

    text: str
    model: str
    wall_time_s: float
    eval_tokens: int
    tokens_per_sec: float
    ollama_ram_mb: float
    ollama_vram_mb: float
    app_rss_mb: float


class LocalLLMClient:
    """HTTP client for local Ollama inference (<4B parameter SLMs only)."""

    def __init__(
        self,
        model: str = "qwen3.5:2b",
        base_url: str = "http://127.0.0.1:11434",
        num_ctx: int = 4096,
        temperature: float = 0.0,
        max_tokens: int = 260,
        think: bool = False,
    ) -> None:
        self.base_url = validate_local_endpoint(base_url)
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.think = think

    def get_memory_snapshot(self) -> tuple[float, float, float]:
        """Return (ollama_total_mb, ollama_vram_mb, python_rss_mb)."""
        app_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        ollama_total_mb = 0.0
        ollama_vram_mb = 0.0
        try:
            ps = requests.get(f"{self.base_url}/api/ps", timeout=5).json()
            for item in ps.get("models", []):
                ollama_total_mb += item.get("size", 0) / (1024 * 1024)
                ollama_vram_mb += item.get("size_vram", 0) / (1024 * 1024)
        except Exception:
            pass
        return round(ollama_total_mb, 1), round(ollama_vram_mb, 1), round(app_rss_mb, 1)

    def health_check(self) -> dict:
        """Verify local Ollama server is reachable and list available local models."""
        resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m.get("name") for m in resp.json().get("models", [])]
        return {"reachable": True, "endpoint": self.base_url, "models": models}

    def generate(self, prompt: str, system: Optional[str] = None, timeout: int = 120) -> GenerationResult:
        """Run deterministic local generation and record timing and memory stats."""
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": self.think,
            "keep_alive": "10m",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if system:
            payload["system"] = system

        t0 = time.perf_counter()
        resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=timeout)
        resp.raise_for_status()
        wall_time_s = time.perf_counter() - t0
        data = resp.json()

        eval_tokens = int(data.get("eval_count") or 0)
        eval_ns = int(data.get("eval_duration") or 0)
        tps = round(eval_tokens / (eval_ns / 1e9), 2) if eval_ns > 0 else 0.0
        ram_mb, vram_mb, rss_mb = self.get_memory_snapshot()

        return GenerationResult(
            text=(data.get("response") or "").strip(),
            model=self.model,
            wall_time_s=round(wall_time_s, 3),
            eval_tokens=eval_tokens,
            tokens_per_sec=tps,
            ollama_ram_mb=ram_mb,
            ollama_vram_mb=vram_mb,
            app_rss_mb=rss_mb,
        )
