"""Page-aware PDF extraction and chunking for academic curriculum documents."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

_HEADER_PATTERNS = [
    re.compile(
        r"AICTE Model Curriculum for UG Degree Course in Computer Science and\s*Engineering\s*\(Artificial Intelligence and\s*Data Science\s*\(AI&DS\)\)",
        re.IGNORECASE,
    ),
]
_SEMESTER_RE = re.compile(r"\bSEMESTER\s*[-–—]?\s*([IVX]+|\d+)\b", re.IGNORECASE)
_APPENDIX_RE = re.compile(r"\bAppendix\s*[-–—]?\s*([IVX]+|\d+)\b", re.IGNORECASE)
_ASSIGNMENT_RE = re.compile(r"\bASSIGNMENT\s+(\d+)\b", re.IGNORECASE)
_COURSE_RE = re.compile(r"Course\s+Code\s*:\s*([A-Z0-9()\-]+)\s+Course\s+Title\s*:\s*(.+)", re.IGNORECASE)


@dataclass
class TextChunk:
    """A single indexed text chunk tied back to its source PDF page."""

    chunk_id: str
    doc_name: str
    pdf_page: int
    printed_page: Optional[str]
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def compute_file_hash(pdf_path: Path) -> str:
    """Return a short SHA-256 fingerprint for cache invalidation."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def clean_page_text(raw_text: str) -> tuple[str, Optional[str]]:
    """Strip repeating headers, PUA glyph boxes, kerning artifacts, and merge orphan list markers."""
    text = raw_text or ""
    for pat in _HEADER_PATTERNS:
        text = pat.sub("", text)

    # Replace Wingdings/Symbol PUA arrow & bullet glyphs instead of rendering missing-glyph boxes
    text = text.replace("\uf0d8", "• ").replace("\uf0b7", "• ").replace("\uf0a7", "• ")
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    # Fix common PDF kerning splits like "four -year" or "self -learning"
    text = re.sub(r"([A-Za-z])\s+-([a-z])", r"\1-\2", text)

    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    # Merge orphan list markers emitted on their own line by pypdf (e.g. "3.\nPut everything...")
    merged: List[str] = []
    i = 0
    while i < len(lines):
        cur = lines[i]
        if i + 1 < len(lines) and re.fullmatch(r"(?:\d{1,2}\.|[•●\-])", cur):
            merged.append(f"{cur} {lines[i + 1]}")
            i += 2
        else:
            merged.append(cur)
            i += 1
    lines = merged

    printed_page: Optional[str] = None
    # Detect standalone printed page number near top or bottom of page
    if lines and re.fullmatch(r"\d{1,3}", lines[0]):
        printed_page = lines.pop(0)
    elif lines and re.fullmatch(r"\d{1,3}", lines[-1]):
        printed_page = lines.pop(-1)

    cleaned = "\n".join(lines).strip()
    return cleaned, printed_page


def _detect_section(text: str, current_section: str) -> str:
    """Update the running section label when a semester, appendix, or course header appears."""
    course_m = _COURSE_RE.search(text)
    if course_m:
        title = course_m.group(2).split("\n")[0].strip()[:60]
        return f"{course_m.group(1).strip()}: {title}"
    app_m = _APPENDIX_RE.search(text)
    if app_m:
        return f"Appendix {app_m.group(1).upper()}"
    sem_m = _SEMESTER_RE.search(text)
    if sem_m:
        return f"Semester {sem_m.group(1).upper()}"
    assign_m = _ASSIGNMENT_RE.search(text)
    if assign_m:
        lines = [ln.strip() for ln in text[assign_m.end():].splitlines() if ln.strip()]
        role = lines[0][:48] if lines else ""
        return f"Assignment {assign_m.group(1)}: {role}".strip(": ")
    if "GENERAL COURSE STRUCTURE" in text.upper():
        return "General Course Structure & Theme"
    if "TABLE OF CONTENTS" in text.upper():
        return "Table of Contents"
    if "COMMITTEE FOR MODEL CURRICULUM" in text.upper():
        return "Committee for Model Curriculum"
    return current_section


def _split_at_course_boundaries(text: str) -> List[str]:
    """Split a page whenever a new 'Course Code :' or 'SEMESTER' block begins mid-page."""
    parts = re.split(
        r"(?=(?:^|\n)(?:Course\s+Code\s*:|SEMESTER\s*(?:[-–—]\s*)?(?:VIII|VII|VI|IV|V|III|II|I)\b|ASSIGNMENT\s+\d+\b))",
        text,
        flags=re.IGNORECASE,
    )
    return [p.strip() for p in parts if p and p.strip()]


def split_text(text: str, chunk_size: int = 900, overlap: int = 180) -> List[str]:
    """Split text into overlapping chunks aligned to word/line boundaries."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer splitting on newline or period in the final 30% of the window
            search_from = start + int(chunk_size * 0.7)
            split_at = max(text.rfind("\n", search_from, end), text.rfind(". ", search_from, end))
            if split_at > search_from:
                end = split_at + 1
            else:
                ws = text.rfind(" ", search_from, end)
                if ws > search_from:
                    end = ws
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        # Prefer starting overlap on a newline if one is nearby, else snap to word boundary
        nl = text.find("\n", next_start, min(end, next_start + 80))
        if nl != -1:
            next_start = nl + 1
        elif next_start > 0 and not text[next_start - 1].isspace():
            sp = text.find(" ", next_start, end)
            if sp != -1:
                next_start = sp + 1
        while next_start < n and text[next_start].isspace():
            next_start += 1
        start = next_start if next_start > start else end
    return chunks


def load_and_chunk_pdf(
    pdf_path: str | Path,
    chunk_size: int = 900,
    overlap: int = 180,
    min_page_chars: int = 40,
) -> tuple[List[TextChunk], dict]:
    """Extract text page-by-page from a PDF and return boundary-aware chunks + stats."""
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    total_pages = len(reader.pages)

    chunks: List[TextChunk] = []
    current_section = "Front Matter"
    content_pages = 0

    for idx, page in enumerate(reader.pages, start=1):
        cleaned, printed_page = clean_page_text(page.extract_text() or "")
        if len(cleaned) < min_page_chars:
            continue
        content_pages += 1
        sub_idx = 0
        for segment in _split_at_course_boundaries(cleaned):
            current_section = _detect_section(segment, current_section)
            for piece in split_text(segment, chunk_size=chunk_size, overlap=overlap):
                chunk_id = f"p{idx:03d}_c{sub_idx:02d}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_name=path.name,
                        pdf_page=idx,
                        printed_page=printed_page,
                        section=current_section,
                        text=piece,
                    )
                )
                sub_idx += 1

    stats = {
        "doc_name": path.name,
        "total_pages": total_pages,
        "content_pages": content_pages,
        "skipped_blank_pages": total_pages - content_pages,
        "total_chunks": len(chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
    }
    return chunks, stats
