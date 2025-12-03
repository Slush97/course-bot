from __future__ import annotations

from pathlib import Path


class FileSystemStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def course_dir(self, course_id: str) -> Path:
        path = self.base_dir / course_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def raw_dir(self, course_id: str) -> Path:
        path = self.course_dir(course_id) / "raw"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_upload(self, course_id: str, filename: str, data: bytes) -> Path:
        raw_dir = self.raw_dir(course_id)
        safe_name = Path(filename).name
        if safe_name != filename or ".." in Path(filename).parts:
            raise ValueError("Invalid filename")
        target = raw_dir / safe_name
        resolved = target.resolve()
        if raw_dir.resolve() not in resolved.parents and raw_dir.resolve() != resolved.parent:
            raise ValueError("Invalid upload path")
        target.write_bytes(data)
        return target
