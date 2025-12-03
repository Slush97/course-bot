from __future__ import annotations

import aiohttp

from .base import LLMClient


class OllamaClient(LLMClient):
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
        system_prompt: str | None = "You are a helpful teaching assistant.",
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json()
            content = self._extract_content(data)
            if content:
                return content
            # Fallback: some models (e.g., vision-focused) may not populate message.content
            fallback = await self._fallback_generate(
                session, prompt, temperature, max_tokens
            )
            if fallback:
                return fallback
            preview = str(data)[:300]
            raise ValueError(f"Ollama returned empty content (raw: {preview})")

    def _extract_content(self, data: dict) -> str | None:
        message = data.get("message", {})
        if isinstance(message, dict):
            raw_content = message.get("content")
            if isinstance(raw_content, str) and raw_content.strip():
                return raw_content.strip()
        raw_response = data.get("response")
        if isinstance(raw_response, str) and raw_response.strip():
            return raw_response.strip()
        return None

    async def _fallback_generate(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str | None:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        async with session.post(f"{self.base_url}/api/generate", json=payload) as resp:
            if resp.status == 404:
                return None
            resp.raise_for_status()
            data = await resp.json()
        text = data.get("response")
        if isinstance(text, str) and text.strip():
            return text.strip()
        return None


class FakeLLM(LLMClient):
    """Deterministic LLM for tests."""

    def __init__(self, response: str = "stubbed response") -> None:
        self.response = response

    async def generate(self, prompt: str, **kwargs: object) -> str:
        return self.response
