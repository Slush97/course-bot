"""
CLI uploader to ingest PDFs without going through Discord.

Usage:
    python -m bot.uploader --course-id 123456 path/to/file1.pdf [file2.pdf ...]

Optional flags:
    --uploader-id  USER_ID
    --uploader-name "Display Name"

Environment:
    - Uses the same DATA_DIR, OLLAMA_BASE_URL, and EMBED_MODEL as the bot.
    - Does NOT require DISCORD_TOKEN (falls back to a placeholder).
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Optional

from bot.config import Settings
from bot.logger import configure_logging, get_logger
from core.embedder import OllamaEmbedder
from core.index import CourseIndex
from core.ingestion import chunk_text, extract_text
from core.models import Chunk
from storage.filesystem_store import FileSystemStore
from storage.sqlite_store import SQLiteMetadataStore

# Set up shared services (no Discord token required here).
settings = Settings.load(require_token=False)
configure_logging()
log = get_logger(__name__)
embedder = OllamaEmbedder(settings.ollama_base_url, settings.embed_model)
store = FileSystemStore(settings.data_dir)
metadata_store = SQLiteMetadataStore(settings.data_dir)
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # local ingest cap; adjust if needed


def _get_index(course_id: str, embed_dim: int) -> CourseIndex:
    index = CourseIndex(course_id, settings.data_dir, embed_dim).load()
    if index.dim != embed_dim:
        raise ValueError(f"Index dim {index.dim} != embedder dim {embed_dim}")
    return index


def _record_metadata(
    *,
    course_id: str,
    filename: str,
    pdf_path: Path,
    chunks: list[Chunk],
    uploader_id: Optional[str],
    uploader_name: Optional[str],
) -> None:
    if not chunks:
        return
    starts = [c.page_start for c in chunks]
    ends = [c.page_end for c in chunks]
    metadata_store.record_upload(
        course_id=course_id,
        filename=filename,
        document_id=Path(filename).stem,
        stored_path=pdf_path,
        uploaded_at=datetime.utcnow().isoformat() + "Z",
        uploader_id=uploader_id,
        uploader_name=uploader_name,
        page_start=min(starts),
        page_end=max(ends),
        num_chunks=len(chunks),
    )


async def ingest_pdf(
    course_id: str,
    file_path: Path,
    uploader_id: Optional[str] = None,
    uploader_name: Optional[str] = None,
) -> int:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Not a file: {file_path}")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are allowed")
    size = file_path.stat().st_size
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(f"File too large (>{MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit)")

    data = file_path.read_bytes()
    pdf_path = store.save_upload(course_id, file_path.name, data)
    pages = await asyncio.to_thread(extract_text, pdf_path)
    document_id = file_path.stem
    chunks = await asyncio.to_thread(
        chunk_text, pages, course_id, document_id, 800, 100
    )
    if not chunks:
        raise ValueError("No text extracted from PDF")
    embeddings = await embedder.embed([c.text for c in chunks])
    index = _get_index(course_id, embeddings.shape[1])
    index.add(embeddings, chunks)
    _record_metadata(
        course_id=course_id,
        filename=file_path.name,
        pdf_path=pdf_path,
        chunks=chunks,
        uploader_id=uploader_id,
        uploader_name=uploader_name,
    )
    log.info(
        "indexed_pdf",
        course_id=course_id,
        filename=file_path.name,
        chunks=len(chunks),
        stored=str(pdf_path),
    )
    return len(chunks)


async def _main_async(args: argparse.Namespace) -> None:
    total_chunks = 0
    for path in args.files:
        try:
            count = await ingest_pdf(
                args.course_id,
                path,
                uploader_id=args.uploader_id,
                uploader_name=args.uploader_name,
            )
            total_chunks += count
            print(f"[ok] {path} -> {count} chunks")
        except Exception as exc:  # pragma: no cover - CLI feedback
            log.error("ingest_failed", file=str(path), error=str(exc))
            print(f"[error] {path}: {exc}")
    print(f"Done. Total chunks indexed: {total_chunks}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest PDFs into the course index without Discord."
    )
    parser.add_argument(
        "--course-id",
        required=True,
        help="Discord guild ID / course identifier used for storage.",
    )
    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="One or more PDF files to ingest.",
    )
    parser.add_argument("--uploader-id", help="Optional uploader user ID.")
    parser.add_argument("--uploader-name", help="Optional uploader display name.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
