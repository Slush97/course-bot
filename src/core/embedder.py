from __future__ import annotations

import aiohttp
import numpy as np


class Embedder:
    async def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class OllamaEmbedder(Embedder):
    def __init__(self, base_url: str, model: str) -> None:
        base = base_url.rstrip("/")
        # Avoid double /api suffix if user passes OLLAMA_BASE_URL with it included
        if base.endswith("/api"):
            base = base[:-4]
        self.base_url = base
        self.model = model

    async def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        async with aiohttp.ClientSession() as session:
            for text in texts:
                payload = {"model": self.model, "prompt": text}
                embedding = await self._fetch_embedding(session, payload)
                vectors.append(embedding)
        return np.array(vectors, dtype="float32")

    async def _fetch_embedding(
        self, session: aiohttp.ClientSession, payload: dict[str, object]
    ) -> list[float]:
        """
        Try both /api/embeddings (current) and /api/embed (older) for compatibility.
        """
        errors: list[str] = []
        for endpoint in ("embeddings", "embed"):
            url = f"{self.base_url}/api/{endpoint}"
            async with session.post(url, json=payload) as resp:
                if resp.status == 404:
                    errors.append(f"{url} returned 404")
                    continue
                resp.raise_for_status()
                data = await resp.json()
            embedding = data.get("embedding")
            if embedding is None:
                embeddings = data.get("embeddings")
                if isinstance(embeddings, list):
                    # Some servers return a list of vectors
                    embedding = (
                        embeddings[0]
                        if embeddings and isinstance(embeddings[0], list)
                        else embeddings
                    )
            if not embedding:
                errors.append(f"{url} returned no embedding field")
                continue
            return embedding

        raise RuntimeError(
            "Ollama embedding endpoint not found. Tried /api/embeddings and /api/embed. "
            "Ensure the Ollama daemon is running with embeddings support and the base URL is correct."
        )


class FakeEmbedder(Embedder):
    """Deterministic embedder for tests."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    async def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            seed = sum(ord(c) for c in text) % 97 + 1
            vec = np.full(self.dim, float(seed), dtype="float32")
            vectors.append(vec)
        return np.stack(vectors)
