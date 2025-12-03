# Session Log (ongoing)

## Context
- Bot: Discord RAG bot (Ollama-first) in `course-bot/`.
- Stack: discord.py, FAISS, pymupdf, structlog; Ollama for embeddings + chat.
- Env: `.env` with `DISCORD_TOKEN`, `OLLAMA_BASE_URL=http://127.0.0.1:11434`, `OLLAMA_MODEL` (e.g., `llama3:8b-instruct-q4_K_M`), `EMBED_MODEL=nomic-embed-text`, `INSTRUCTOR_ROLE=Instructor`.

## What we’ve done
- Scaffolded repo with tooling (black/ruff/mypy/pytest/bandit/pip-audit) and commands `/ping`, `/course upload` (instructor/Manage Server gated), `/ask`.
- Fixed logging (structlog), Ollama embedder batch issue, and LLM client to use Ollama chat API.
- Instructor guard now allows either Instructor role name or Manage Server.
- Indexed a syllabus successfully after the guard fix.

## Current blockers
- Ollama daemon was not running; now runs but reports **0 B VRAM** → GPU not detected, so it’s in CPU/low-VRAM mode.
- Need NVIDIA drivers/CUDA so Ollama sees the 3070 Ti.
- Asking `/ask` failed earlier due to Ollama API unreachable; once daemon is up and GPU works, retry.

## Next actions
1) GPU drivers: ensure `nvidia-smi` works. If not, install:
   - `sudo pacman -S nvidia-dkms nvidia-utils nvidia-settings cuda` (then reboot).
   - After reboot: `nvidia-smi` should show the GPU; `ldconfig -p | grep libcuda` should list `libcuda`.
2) Start Ollama (one instance):
   - `ollama serve` (keep terminal open) or create a user systemd service pointing to `/usr/bin/ollama serve`.
   - Verify API: `curl -s http://127.0.0.1:11434/api/version` and `/api/tags`.
3) Pull models with daemon running: `ollama pull nomic-embed-text` and `ollama pull llama3:8b-instruct-q4_K_M`.
4) Restart bot: `source .venv/bin/activate && PYTHONPATH=src python -m bot.main`.
5) Test: `/ping`, `/course upload` (with Instructor role or Manage Server), then `/ask "When is the final?"`.

## Notes
- If role checks still block uploads, adjust `INSTRUCTOR_ROLE` in `.env` or swap to a specific permission check.
- If Ollama still shows 0 VRAM after drivers, capture the first ~15 lines of `ollama serve` output to debug detection.
- Embedding calls now try both `/api/embeddings` and `/api/embed` and strip a trailing `/api` from `OLLAMA_BASE_URL`; a 404 usually means the Ollama daemon is too old or not running.
- `/ask` now bypasses course context entirely (pure chat, no sources). `/course_ask` remains course-only RAG with sources and “don’t know” fallback.

## Session 2025-12-03
- Bot failed initially with `ModuleNotFoundError: bot` → run with `PYTHONPATH=src` or install editable; added `run-bot.sh` that activates `.venv` and sets `PYTHONPATH`.
- Missing dependencies showed `ModuleNotFoundError: discord` → install via `pip install -r requirements-dev.txt`.
- `/ask` error 404 from Ollama chat: `model 'llama3' not found`; only `llama3:8b-instruct-q4_K_M` and `nomic-embed-text` pulled. Fixed by setting `OLLAMA_MODEL=llama3:8b-instruct-q4_K_M` (or pulling `llama3`). Suggested faster models `llama3.2:1b/3b` to reduce cold start.
- Added Discord-friendly responses: chunk messages under 2000 chars, convert tables to bullets, label sections (`Answer`, `Sources`), and aggregate sources per document (e.g., `- syllabus (pp.1-9)`).
