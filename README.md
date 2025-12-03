# Course RAG Discord Bot (Ollama-first)

Local-first Discord bot that answers course questions from your PDFs. Runs on your machine, stores data locally, and replies in Discord with cited page ranges.

## Features (student-friendly)
- Upload a PDF and ask questions; answers include page ranges from your docs.
- Simple commands: `/course upload`, `/course_ask`, `/ask`, `/docs list`, `/setup`.
- Works with local Ollama; no cloud calls. Everything stays in `data/`.
- Handles Discord’s upload limits via local/GUI ingestion helpers.

## Quickstart (no deep DevOps required)
1) Install Python 3.11+ and Git.  
2) Create venv: `python -m venv .venv && source .venv/bin/activate`  
3) Install deps: `pip install -r requirements-dev.txt`  
4) Copy `.env.example` → `.env`, fill `DISCORD_TOKEN`, optional `DATA_DIR`.  
5) Pull models once: `ollama pull llama3` and `ollama pull nomic-embed-text`.  
6) Run: `./run-bot.sh` (Ctrl+C shows restart/quit menu).  

## What you need
- Python 3.11+, a Discord bot token with application commands enabled.
- Ollama running locally (defaults to `http://localhost:11434`).
- A Discord “server ID” (course ID) — right-click server name with Developer Mode on → Copy Server ID.

## Env Vars
- `DISCORD_TOKEN` (required)
- `OLLAMA_BASE_URL` (default `http://localhost:11434`, trailing `/api` stripped)
- `OLLAMA_MODEL` (default `llama3`)
- `EMBED_MODEL` (default `nomic-embed-text`)
- `DATA_DIR` (default `./data`)
- `LLM_PROVIDER` (default `ollama`)

## Commands (Discord)
- `/ping` — health check.
- `/course upload <pdf>` — add a PDF (PDF only, max ~100 MB over Discord).
- `/docs list` — see what’s been indexed.
- `/setup "course context"` — optional notes (syllabus-style hints).
- `/course_ask "question"` — answers only from your PDFs + context; cites pages.
- `/ask "question"` — general chat; no sources.

## Local Ingestion (bypass Discord limits)
- CLI: `python -m bot.uploader --course-id <guild_id> file.pdf [file2.pdf ...]` (local cap ~100 MB)
- GUI picker: `./ingest-picker.sh` (prompts for course ID, opens a file dialog)

## Runtime Controls
- `./run-bot.sh` loop: after exit or Ctrl+C, choose restart/quit.
- Console commands on stdin: `help`, `ping`, `quit` while bot runs.

## Data Layout (in `DATA_DIR`)
- `metadata.db` — SQLite metadata (uploads, course context).
- `<guild_id>/raw/` — uploaded PDFs.
- `<guild_id>/chunks.json` — chunk metadata.
- `<guild_id>/index.faiss` — FAISS index.

Inspect metadata (optional): `sqlite3 data/metadata.db "SELECT * FROM uploads LIMIT 5;"`

## Testing & Tooling
- Tests: `pytest`
- Lint/format/type: `ruff`, `black`, `mypy`
- Security: `bandit`, `pip-audit`
- Pre-commit: `pre-commit install`

## Troubleshooting
- Embeddings endpoint 404: ensure Ollama running; verify with  
  `curl -H "Content-Type: application/json" http://127.0.0.1:11434/api/embeddings -d '{"model":"nomic-embed-text","prompt":"test"}'`
- Wrong model: pull the tag in `OLLAMA_MODEL`.
- Large files: use the CLI/GUI ingesters instead of Discord.
- Upload errors: ensure PDF extension and size under ~100 MB; invalid filenames are rejected for safety.
- Need the server ID? Enable Discord Developer Mode → right-click server name → Copy Server ID.

## Notes on Formatting
- Answers are formatted for Discord: concise bullets/paragraphs, fenced code with language hints, sources listed with document + page ranges.
