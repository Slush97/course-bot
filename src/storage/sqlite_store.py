from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass
class UploadRecord:
    course_id: str
    filename: str
    document_id: str
    stored_path: str
    uploaded_at: str
    uploader_id: Optional[str]
    uploader_name: Optional[str]
    page_start: Optional[int]
    page_end: Optional[int]
    num_chunks: Optional[int]
    file_size: Optional[int]


@dataclass
class CourseContextRecord:
    course_id: str
    content: str
    updated_at: str
    setter_id: Optional[str]
    setter_name: Optional[str]


class SQLiteMetadataStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "metadata.db"
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    course_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    uploader_id TEXT,
                    uploader_name TEXT,
                    page_start INTEGER,
                    page_end INTEGER,
                    num_chunks INTEGER,
                    file_size INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS course_contexts (
                    course_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    setter_id TEXT,
                    setter_name TEXT
                )
                """
            )
            conn.commit()

    @contextmanager
    def _connect(self) -> Iterable[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def record_upload(
        self,
        *,
        course_id: str,
        filename: str,
        document_id: str,
        stored_path: Path,
        uploaded_at: str,
        uploader_id: Optional[str],
        uploader_name: Optional[str],
        page_start: Optional[int],
        page_end: Optional[int],
        num_chunks: Optional[int],
    ) -> None:
        file_size = stored_path.stat().st_size if stored_path.exists() else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO uploads (
                    course_id,
                    filename,
                    document_id,
                    stored_path,
                    uploaded_at,
                    uploader_id,
                    uploader_name,
                    page_start,
                    page_end,
                    num_chunks,
                    file_size
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    course_id,
                    filename,
                    document_id,
                    str(stored_path),
                    uploaded_at,
                    uploader_id,
                    uploader_name,
                    page_start,
                    page_end,
                    num_chunks,
                    file_size,
                ),
            )
            conn.commit()

    def list_uploads(self, course_id: str) -> List[UploadRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT course_id, filename, document_id, stored_path, uploaded_at,
                       uploader_id, uploader_name, page_start, page_end, num_chunks, file_size
                FROM uploads
                WHERE course_id = ?
                ORDER BY uploaded_at DESC
                """,
                (course_id,),
            ).fetchall()
        return [
            UploadRecord(
                course_id=row[0],
                filename=row[1],
                document_id=row[2],
                stored_path=row[3],
                uploaded_at=row[4],
                uploader_id=row[5],
                uploader_name=row[6],
                page_start=row[7],
                page_end=row[8],
                num_chunks=row[9],
                file_size=row[10],
            )
            for row in rows
        ]

    def set_course_context(
        self,
        *,
        course_id: str,
        content: str,
        updated_at: str,
        setter_id: Optional[str],
        setter_name: Optional[str],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO course_contexts (course_id, content, updated_at, setter_id, setter_name)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(course_id) DO UPDATE SET
                    content=excluded.content,
                    updated_at=excluded.updated_at,
                    setter_id=excluded.setter_id,
                    setter_name=excluded.setter_name
                """,
                (course_id, content, updated_at, setter_id, setter_name),
            )
            conn.commit()

    def get_course_context(self, course_id: str) -> Optional[CourseContextRecord]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT course_id, content, updated_at, setter_id, setter_name
                FROM course_contexts
                WHERE course_id = ?
                """,
                (course_id,),
            ).fetchone()
        if not row:
            return None
        return CourseContextRecord(
            course_id=row[0],
            content=row[1],
            updated_at=row[2],
            setter_id=row[3],
            setter_name=row[4],
        )
