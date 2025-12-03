import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    discord_token: str
    data_dir: Path
    ollama_base_url: str
    ollama_model: str
    embed_model: str
    llm_provider: Literal["ollama", "openai", "local"] = "ollama"

    @classmethod
    def load(cls, require_token: bool = True) -> "Settings":
        token = os.getenv("DISCORD_TOKEN")
        if require_token and not token:
            raise RuntimeError("DISCORD_TOKEN is required")
        token = token or "placeholder"

        ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
        embed_model = os.getenv("EMBED_MODEL", "nomic-embed-text")

        return cls(
            discord_token=token,
            data_dir=Path(os.getenv("DATA_DIR", "./data")),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=ollama_model,
            embed_model=embed_model,
            llm_provider=os.getenv("LLM_PROVIDER", "ollama"),  # future adapters
        )
