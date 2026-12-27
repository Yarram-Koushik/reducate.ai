"""Local hybrid retrieval (Ollama nomic-embed-text + Okapi BM25 + Reciprocal Rank Fusion)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import requests

from src.pdf_loader import TextChunk, compute_file_hash, load_and_chunk_pdf

RetrievalMode = Literal["dense", "bm25", "hybrid"]
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[.\-][a-zA-Z0-9]+)*")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "to", "for", "is", "are",
    "was", "were", "be", "been", "with", "by", "as", "at", "from", "that",
    "this", "which", "what", "who", "how", "many", "much", "does", "do", "did",
    "it", "its", "can", "will", "be", "have", "has", "had",
}


def tokenize(text: str) -> List[str]:
    """Tokenize text while preserving alphanumeric course codes like PC208 or HS104."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


class BM25Index:
    """Lightweight Okapi BM25 sparse retriever in pure Python/NumPy."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[List[str]] = [tokenize(t) for t in texts]
        self.n_docs = len(self.doc_tokens)
        self.doc_lens = np.array([len(toks) for toks in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs else 1.0

        self.tf: List[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        df: Counter[str] = Counter()
        for counts in self.tf:
            for term in counts:
                df[term] += 1

        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        """Compute BM25 scores for every chunk in the corpus."""
        q_tokens = tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not q_tokens or self.n_docs == 0:
            return scores

        for term in q_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, counts in enumerate(self.tf):
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / self.avgdl))
                scores[i] += idf * ((freq * (self.k1 + 1.0)) / denom)
        return scores


@dataclass
class RetrievedChunk:
    """A retrieved chunk enriched with retrieval score and rank."""

    chunk: TextChunk
    score: float
    dense_score: float
    bm25_score: float
    rank: int


def embed_text_ollama(
    text: str,
    model: str = "nomic-embed-text:latest",
    base_url: str = "http://127.0.0.1:11434",
    timeout: int = 60,
) -> np.ndarray:
    """Request a single normalized embedding vector from local Ollama."""
    resp = requests.post(
        f"{base_url.rstrip('/')}/api/embeddings",
        json={"model": model, "prompt": text},
        timeout=timeout,
    )
    resp.raise_for_status()
    vec = np.array(resp.json()["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def embed_batch_ollama(
    texts: Sequence[str],
    model: str = "nomic-embed-text:latest",
    base_url: str = "http://127.0.0.1:11434",
    timeout: int = 120,
) -> np.ndarray:
    """Request normalized embeddings for a batch via /api/embed (with single-item fallback)."""
    resp = requests.post(
        f"{base_url.rstrip('/')}/api/embed",
        json={"model": model, "input": list(texts)},
        timeout=timeout,
    )
    if resp.status_code == 200 and "embeddings" in resp.json():
        mat = np.array(resp.json()["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return mat / norms
    return np.vstack([embed_text_ollama(t, model=model, base_url=base_url, timeout=timeout) for t in texts])


class HybridRetriever:
    """Manages local disk-cached embeddings + BM25 index for a PDF document."""

    def __init__(
        self,
        chunks: List[TextChunk],
        embeddings: np.ndarray,
        doc_stats: dict,
        embed_model: str = "nomic-embed-text:latest",
        base_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.doc_stats = doc_stats
        self.embed_model = embed_model
        self.base_url = base_url
        self.bm25 = BM25Index([f"{c.section}\n{c.text}" for c in chunks])

    @classmethod
    def from_pdf(
        cls,
        pdf_path: str | Path,
        cache_dir: str | Path = "index",
        chunk_size: int = 900,
        overlap: int = 180,
        embed_model: str = "nomic-embed-text:latest",
        base_url: str = "http://127.0.0.1:11434",
        progress_callback=None,
    ) -> "HybridRetriever":
        """Load cached index if matching fingerprint exists; otherwise build and cache locally."""
        path = Path(pdf_path)
        doc_hash = compute_file_hash(path)
        key = f"{path.stem}_{doc_hash}_cs{chunk_size}_ov{overlap}"
        target_dir = Path(cache_dir) / key
        chunks_file = target_dir / "chunks.json"
        emb_file = target_dir / "embeddings.npy"
        stats_file = target_dir / "stats.json"

        if chunks_file.exists() and emb_file.exists() and stats_file.exists():
            chunks_raw = json.loads(chunks_file.read_text(encoding="utf-8"))
            chunks = [TextChunk(**item) for item in chunks_raw]
            embeddings = np.load(emb_file)
            stats = json.loads(stats_file.read_text(encoding="utf-8"))
            stats["loaded_from_cache"] = True
            return cls(chunks, embeddings, stats, embed_model=embed_model, base_url=base_url)

        chunks, stats = load_and_chunk_pdf(path, chunk_size=chunk_size, overlap=overlap)
        vectors: List[np.ndarray] = []
        total = len(chunks)
        batch_size = 24
        for start in range(0, total, batch_size):
            batch_texts = [c.text for c in chunks[start : start + batch_size]]
            mat = embed_batch_ollama(batch_texts, model=embed_model, base_url=base_url)
            vectors.append(mat)
            if progress_callback:
                progress_callback(min(start + batch_size, total), total)

        embeddings = np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 768), dtype=np.float32)
        target_dir.mkdir(parents=True, exist_ok=True)
        chunks_file.write_text(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(emb_file, embeddings)
        stats["loaded_from_cache"] = False
        stats_file.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        return cls(chunks, embeddings, stats, embed_model=embed_model, base_url=base_url)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        rrf_k: int = 60,
    ) -> Tuple[List[RetrievedChunk], dict]:
        """Retrieve top_k chunks using dense, bm25, or Reciprocal Rank Fusion (hybrid)."""
        if not self.chunks:
            return [], {"max_dense": 0.0, "max_bm25": 0.0}

        bm25_scores = self.bm25.score_all(query)
        if mode == "bm25":
            dense_scores = np.zeros(len(self.chunks), dtype=np.float32)
        else:
            q_vec = embed_text_ollama(query, model=self.embed_model, base_url=self.base_url)
            dense_scores = self.embeddings @ q_vec

        n = len(self.chunks)
        if mode == "dense":
            final_scores = dense_scores
        elif mode == "bm25":
            final_scores = bm25_scores
        else:
            dense_order = np.argsort(-dense_scores)
            bm25_order = np.argsort(-bm25_scores)
            rrf_scores = np.zeros(n, dtype=np.float32)
            for rank_idx, doc_idx in enumerate(dense_order, start=1):
                rrf_scores[doc_idx] += 1.2 / (rrf_k + rank_idx)
            for rank_idx, doc_idx in enumerate(bm25_order, start=1):
                if bm25_scores[doc_idx] > 0:
                    rrf_scores[doc_idx] += 1.0 / (rrf_k + rank_idx)
            final_scores = rrf_scores

        top_indices = np.argsort(-final_scores)[:top_k]
        results = [
            RetrievedChunk(
                chunk=self.chunks[int(idx)],
                score=float(final_scores[int(idx)]),
                dense_score=float(dense_scores[int(idx)]),
                bm25_score=float(bm25_scores[int(idx)]),
                rank=rank_pos,
            )
            for rank_pos, idx in enumerate(top_indices, start=1)
        ]
        signals = {
            "max_dense": float(dense_scores.max()) if len(dense_scores) else 0.0,
            "max_bm25": float(bm25_scores.max()) if len(bm25_scores) else 0.0,
        }
        return results, signals
