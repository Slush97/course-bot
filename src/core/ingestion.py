from __future__ import annotations

import uuid
from pathlib import Path
from typing import Iterable, List, Tuple

import fitz  # pymupdf

from .models import Chunk


def extract_text(pdf_path: Path) -> List[Tuple[int, str]]:
    """Return list of (page_number, text)."""
    doc = fitz.open(pdf_path)
    pages: List[Tuple[int, str]] = []
    for idx, page in enumerate(doc):
        pages.append((idx + 1, page.get_text("text")))
    return pages


def chunk_text(
    pages: Iterable[Tuple[int, str]],
    course_id: str,
    document_id: str,
    max_tokens: int = 800,
    overlap: int = 100,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    stride = max_tokens - overlap if max_tokens > overlap else max_tokens
    for page_number, text in pages:
        words = text.split()
        for start in range(0, len(words), stride):
            end = min(start + max_tokens, len(words))
            piece = " ".join(words[start:end]).strip()
            if not piece:
                continue
            chunk_id = str(uuid.uuid4())
            chunks.append(
                Chunk(
                    id=chunk_id,
                    course_id=course_id,
                    document_id=document_id,
                    page_start=page_number,
                    page_end=page_number,
                    text=piece,
                )
            )
    return chunks
