from __future__ import annotations


class LLMClient:
    async def generate(self, prompt: str, **kwargs: object) -> str:  # pragma: no cover - interface
        raise NotImplementedError
