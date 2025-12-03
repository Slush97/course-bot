from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Chunk:
    id: str
    course_id: str
    document_id: str
    page_start: int
    page_end: int
    text: str
    score: Optional[float] = None


@dataclass
class DocumentMetadata:
    id: str
    course_id: str
    filename: str
    num_chunks: int
    doc_type: str = "unspecified"
