from __future__ import annotations

from typing import Iterable, List, Optional

from .models import Chunk


def _format_context_lines(
    chunks: Iterable[Chunk],
    course_context: Optional[str] = None,
) -> str:
    context_lines: List[str] = []
    if course_context:
        context_lines.append(f"[course] {course_context}")
    for idx, chunk in enumerate(chunks, start=1):
        context_lines.append(
            f"[{idx}] pages {chunk.page_start}-{chunk.page_end}: {chunk.text}"
        )
    return "\n".join(context_lines)


def build_prompt(
    question: str,
    chunks: Iterable[Chunk],
    course_name: str | None = None,
    course_context: Optional[str] = None,
) -> str:
    return build_prompt_docs(
        question=question,
        chunks=chunks,
        course_name=course_name,
        course_context=course_context,
    )


def build_prompt_docs(
    question: str,
    chunks: Iterable[Chunk],
    course_name: str | None = None,
    course_context: Optional[str] = None,
) -> str:
    context_block = _format_context_lines(chunks, course_context)
    header = "You are a course teaching assistant."
    if course_name:
        header = f"You are a teaching assistant for {course_name}."
    rules = (
        "Use only the provided context to answer. "
        "If the context does not contain the answer, say you do not know. "
        "Format for Discord: avoid tables, prefer short paragraphs or bullet lists, "
        "keep the answer concise, and wrap any code in triple backticks with a language hint."
    )
    return f"{header}\n{rules}\n\nContext:\n{context_block}\n\nQuestion: {question}\nAnswer:"


def build_general_prompt(
    question: str,
    chunks: Iterable[Chunk],
    course_name: str | None = None,
    course_context: Optional[str] = None,
) -> str:
    context_block = _format_context_lines(chunks, course_context)
    course_hint = f"For course: {course_name}." if course_name else ""
    guidance = (
        "Answer the question directly. "
        "If the provided context or document snippets look relevant, use them and cite chunk numbers. "
        "If they are unrelated, answer normally. Be brief and practical. "
        "Avoid refusing harmless requests; only decline clearly illegal or unsafe instructions. "
        "Prefer concise bullet lists or short paragraphs, and wrap any code in triple backticks with a language hint."
    )
    prefix = f"{course_hint}\n" if course_hint else ""
    return f"{prefix}{guidance}\n\nContext (optional):\n{context_block}\n\nQuestion: {question}\nAnswer:"


def summarize_sources(chunks: Iterable[Chunk]) -> str:
    parts = []
    for chunk in chunks:
        parts.append(f"{chunk.document_id} pp.{chunk.page_start}-{chunk.page_end}")
    return ", ".join(parts)
