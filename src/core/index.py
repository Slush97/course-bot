from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List

import faiss
import numpy as np

from .models import Chunk


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


class CourseIndex:
    def __init__(self, course_id: str, data_dir: Path, dim: int) -> None:
        self.course_id = course_id
        self.data_dir = Path(data_dir)
        self.dim = dim
        self.course_dir = self.data_dir / course_id
        self.index_path = self.course_dir / "index.faiss"
        self.meta_path = self.course_dir / "chunks.json"
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: List[Chunk] = []
        self.course_dir.mkdir(parents=True, exist_ok=True)

    def load(self) -> "CourseIndex":
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.dim = self.index.d
        if self.meta_path.exists():
            with self.meta_path.open() as f:
                loaded = json.load(f)
                self.chunks = [Chunk(**item) for item in loaded]
        return self

    def save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w") as f:
            json.dump([asdict(chunk) for chunk in self.chunks], f, indent=2)

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embeddings and chunks length mismatch")
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"Embedding dim {embeddings.shape[1]} != index dim {self.dim}")
        normalized = _normalize(embeddings.astype("float32"))
        self.index.add(normalized)
        self.chunks.extend(chunks)
        self.save()

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Chunk]:
        if self.index.ntotal == 0:
            return []
        normalized = _normalize(query_embedding.astype("float32"))
        scores, indices = self.index.search(normalized, k)
        results: List[Chunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            chunk.score = float(score)
            results.append(chunk)
        return results
