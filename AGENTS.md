# Repository Guidelines

## Project Structure & Module Organization
- `src/bot/`: Discord bot entrypoint (`main.py`), CLI uploader (`uploader.py`), auth/config/logging helpers.
- `src/core/`: Ingestion (`ingestion.py`), embeddings, FAISS index, RAG prompt helpers, LLM client.
- `src/storage/`: SQLite metadata store and filesystem store.
- `tests/`: Add Python tests here (pytest).
- `data/`: Runtime artifacts (indexes, metadata.db, raw uploads). Do not commit.
- Shell helpers: `run-bot.sh` (launch bot), `ingest-picker.sh` (GUI PDF picker for ingestion), `run-bot.sh` respects `.venv`.

## Build, Test, and Development Commands
- Install deps: `pip install -r requirements.txt` (add `-r requirements-dev.txt` for tooling).
- Run bot: `./run-bot.sh` (Ctrl+C for restart/quit menu). Direct module: `python -m bot.main`.
- Ingest PDF locally (bypass Discord): `python -m bot.uploader --course-id <guild_id> file.pdf`.
- GUI ingest picker: `./ingest-picker.sh` (prompts for course ID, opens file chooser).
- Tests: `pytest`.
- Lint/format (if used): `ruff .`, `black .`, `mypy src`.

## Coding Style & Naming Conventions
- Python 3: prefer type hints, f-strings, and concise functions.
- Formatting: use `black` (default settings) and `ruff` for linting; keep imports clean.
- Naming: snake_case for variables/functions, PascalCase for classes. Keep module-level constants uppercase.
- Logging: use `bot.logger` utilities; prefer structured info/error fields.

## Testing Guidelines
- Framework: pytest. Place tests under `tests/` mirroring module paths.
- Name tests `test_*.py` and functions `test_*`.
- When adding ingestion/index changes, cover edge cases (empty PDFs, no chunks, permission failures).

## Commit & Pull Request Guidelines
- Commit messages: imperative, concise (e.g., “Add ingest picker CLI”). Squash if history is noisy.
- PRs should summarize changes, note tests run, and mention any config/env variables (e.g., `DATA_DIR`, `DISCORD_TOKEN`, `OLLAMA_BASE_URL`).
- Include screenshots/log excerpts only when UX/log output changes.

## Security & Configuration Tips
- Required env vars: `DISCORD_TOKEN`, `DATA_DIR` (default `./data`), `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `EMBED_MODEL`.
- Do not commit `data/` contents or secrets. Verify permissions before posting to Discord channels.
- Discord upload limit is 10 MB; use the CLI or picker scripts for larger PDFs. 
