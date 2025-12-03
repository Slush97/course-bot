from __future__ import annotations

import asyncio
import sys
from contextlib import suppress
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional
from datetime import datetime

import discord
import numpy as np
from discord import app_commands

from bot.config import Settings
from bot.logger import configure_logging, get_logger
from core.embedder import OllamaEmbedder
from core.ingestion import chunk_text, extract_text
from core.llm_client.ollama_client import OllamaClient
from core.models import Chunk
from core.index import CourseIndex
from core.rag import build_prompt_docs
from storage.filesystem_store import FileSystemStore
from storage.sqlite_store import SQLiteMetadataStore

settings = Settings.load()
configure_logging()
log = get_logger(__name__)

intents = discord.Intents.default()
intents.message_content = False
client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)

embedder = OllamaEmbedder(settings.ollama_base_url, settings.embed_model)
llm_client = OllamaClient(settings.ollama_base_url, settings.ollama_model)
store = FileSystemStore(settings.data_dir)
metadata_store = SQLiteMetadataStore(settings.data_dir)
MAX_DISCORD_MESSAGE_LEN = 2000
CODE_LANG_FALLBACK = "text"
MAX_TOKENS = 768  # Allow more complete answers while still within reasonable limits
CONTEXT_CHUNKS = 8  # Number of retrieved chunks to include in prompts
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # guardrail for Discord uploads
_animation_ran = False


def _get_index(course_id: str, embed_dim: int) -> CourseIndex:
    index = CourseIndex(course_id, settings.data_dir, embed_dim).load()
    if index.dim != embed_dim:
        raise ValueError(f"Index dim {index.dim} != embedder dim {embed_dim}")
    return index


async def _index_pdf(
    course_id: str,
    filename: str,
    data: bytes,
    uploader_id: Optional[str] = None,
    uploader_name: Optional[str] = None,
) -> int:
    pdf_path = store.save_upload(course_id, filename, data)
    pages = await asyncio.to_thread(extract_text, pdf_path)
    document_id = Path(filename).stem
    chunks = await asyncio.to_thread(
        chunk_text, pages, course_id, document_id, 800, 100
    )
    if not chunks:
        raise ValueError("No text extracted from PDF")
    embeddings = await embedder.embed([c.text for c in chunks])
    index = _get_index(course_id, embeddings.shape[1])
    index.add(embeddings, chunks)
    _record_metadata(
        course_id=course_id,
        filename=filename,
        pdf_path=pdf_path,
        chunks=chunks,
        uploader_id=uploader_id,
        uploader_name=uploader_name,
    )
    log.info(
        "indexed_pdf",
        course_id=course_id,
        filename=filename,
        chunks=len(chunks),
    )
    return len(chunks)


def _record_metadata(
    *,
    course_id: str,
    filename: str,
    pdf_path: Path,
    chunks: list[Chunk],
    uploader_id: Optional[str],
    uploader_name: Optional[str],
) -> None:
    if not chunks:
        return
    starts = [c.page_start for c in chunks]
    ends = [c.page_end for c in chunks]
    metadata_store.record_upload(
        course_id=course_id,
        filename=filename,
        document_id=Path(filename).stem,
        stored_path=pdf_path,
        uploaded_at=datetime.utcnow().isoformat() + "Z",
        uploader_id=uploader_id,
        uploader_name=uploader_name,
        page_start=min(starts),
        page_end=max(ends),
        num_chunks=len(chunks),
    )


def _get_course_context_text(course_id: str) -> Optional[str]:
    context_record = metadata_store.get_course_context(course_id)
    return context_record.content if context_record else None


async def _answer_course_question(
    course_id: str, question: str, course_name: Optional[str]
) -> str:
    query_emb = await embedder.embed([question])
    index = _get_index(course_id, query_emb.shape[1])
    hits: list[Chunk] = index.search(query_emb, k=CONTEXT_CHUNKS)
    if not hits:
        return "No course materials indexed yet."
    prompt = build_prompt_docs(
        question,
        hits,
        course_name=course_name,
        course_context=_get_course_context_text(course_id),
    )
    try:
        answer = await llm_client.generate(
            prompt, temperature=0.2, max_tokens=MAX_TOKENS
        )
    except ValueError as exc:
        log.error("llm_empty_course", error=str(exc))
        return "I could not generate an answer right now."
    formatted_answer = _format_answer_text(answer)
    sources_md = _format_sources(hits)
    return f"**Answer**\n{formatted_answer}\n\n**Sources (course docs)**\n{sources_md}"


async def _answer_general_question(
    course_id: str, question: str, course_name: Optional[str]
) -> str:
    try:
        answer = await llm_client.generate(
            question, temperature=0.3, max_tokens=MAX_TOKENS, system_prompt=None
        )
    except ValueError as exc:
        log.error("llm_empty_general", error=str(exc))
        return "**Answer**\nI could not generate an answer right now."
    formatted_answer = _format_answer_text(answer)
    return f"**Answer**\n{formatted_answer}"


def _format_sources(chunks: Iterable[Chunk]) -> str:
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.document_id].append((chunk.page_start, chunk.page_end))
    lines = []
    for doc_id, ranges in grouped.items():
        ranges.sort()
        start = ranges[0][0]
        end = ranges[-1][1]
        if start == end:
            ranges_str = f"p.{start}"
        else:
            ranges_str = f"pp.{start}-{end}"
        lines.append(f"- {doc_id} ({ranges_str})")
    return "\n".join(lines)


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2


def _convert_table_block_to_bullets(table_lines: list[str]) -> list[str]:
    cleaned_rows = []
    for raw in table_lines:
        cells = [cell.strip() for cell in raw.strip()[1:-1].split("|")]
        cleaned_rows.append(cells)
    if not cleaned_rows:
        return table_lines
    header = cleaned_rows[0]
    data_rows = cleaned_rows[1:]
    # Drop separator rows like | --- | --- |
    data_rows = [
        row for row in data_rows if not all(re.fullmatch(r"-+", cell) for cell in row)
    ]
    bullets = []
    for row in data_rows:
        if len(row) != len(header):
            bullets.append(f"- {' | '.join(row)}")
            continue
        pairs = []
        for name, value in zip(header, row):
            if name:
                pairs.append(f"{name}: {value}")
            else:
                pairs.append(value)
        bullets.append(f"- {', '.join(pairs)}")
    return bullets or table_lines


def _format_answer_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "I could not generate an answer right now."
    lines = stripped.splitlines()
    converted: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_table_row(line):
            table_block: list[str] = []
            while i < len(lines) and _is_table_row(lines[i]):
                table_block.append(lines[i])
                i += 1
            converted.extend(_convert_table_block_to_bullets(table_block))
            continue
        converted.append(line)
        i += 1

    wrapped = _wrap_code_sections(converted)
    return "\n".join(wrapped).strip()


def _looks_like_code_line(line: str) -> bool:
    code_markers = [
        "def ",
        "class ",
        "import ",
        "from ",
        "return ",
        "{",
        "}",
        ";",
        "==",
        "!=",
        "=>",
    ]
    trimmed = line.lstrip()
    if trimmed.startswith("#"):
        return True
    if trimmed.startswith(("if ", "for ", "while ", "try", "except", "with ")):
        return True
    if trimmed.startswith(("function ", "const ", "let ", "var ")):
        return True
    if len(trimmed) > 2 and trimmed[0].isdigit() and "->" in trimmed:
        return True
    return any(marker in line for marker in code_markers)


def _wrap_code_sections(lines: list[str]) -> list[str]:
    if any("```" in line for line in lines):
        return lines

    output: list[str] = []
    buffer: list[str] = []
    for line in lines:
        if _looks_like_code_line(line):
            buffer.append(line)
            continue
        if buffer:
            output.append(f"```{CODE_LANG_FALLBACK}")
            output.extend(buffer)
            output.append("```")
            buffer = []
        output.append(line)

    if buffer:
        output.append(f"```{CODE_LANG_FALLBACK}")
        output.extend(buffer)
        output.append("```")
    return output


def _load_chunks(course_id: str) -> list[Chunk]:
    meta_path = settings.data_dir / course_id / "chunks.json"
    if not meta_path.exists():
        return []
    with meta_path.open() as f:
        data = json.load(f)
    return [Chunk(**item) for item in data]


def _list_documents(course_id: str) -> str:
    records = metadata_store.list_uploads(course_id)
    if records:
        lines = ["**Documents**"]
        for rec in records:
            page_info = ""
            if rec.page_start is not None and rec.page_end is not None:
                page_info = (
                    f" (pp.{rec.page_start}-{rec.page_end})"
                    if rec.page_start != rec.page_end
                    else f" (p.{rec.page_start})"
                )
            size_info = f" — {rec.file_size // 1024} KB" if rec.file_size else ""
            uploaded = f" — uploaded {rec.uploaded_at}"
            lines.append(f"- {rec.filename}{page_info}{size_info}{uploaded}")
        return "\n".join(lines)

    # Fallback to filesystem if no records yet
    raw_dir = store.raw_dir(course_id)
    files = sorted(p for p in raw_dir.iterdir() if p.is_file())
    if not files:
        return "No documents uploaded yet."

    lines = ["**Documents**"]
    for file in files:
        lines.append(f"- {file.name}")
    return "\n".join(lines)


async def _send_message(interaction: discord.Interaction, message: str) -> None:
    text = message.strip()
    if not text:
        await interaction.followup.send("No response.")
        return

    for chunk in _split_for_discord(text):
        await interaction.followup.send(chunk)


def _split_for_discord(text: str) -> list[str]:
    chunks: list[str] = []
    current = []
    current_len = 0
    in_code = False
    fence_line = ""

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n".join(current).strip())
            current = []
            current_len = 0

    lines = text.splitlines()
    for line in lines:
        line_len = len(line) + 1  # account for newline join
        is_fence = line.strip().startswith("```")
        if is_fence:
            if in_code and current_len + line_len > MAX_DISCORD_MESSAGE_LEN:
                current.append("```")
                flush()
                current.append(line)
                current_len = len(line) + 1
            else:
                if current_len + line_len > MAX_DISCORD_MESSAGE_LEN:
                    flush()
                current.append(line)
                current_len += line_len
            in_code = not in_code
            fence_line = line if in_code else ""
            continue

        if current_len + line_len > MAX_DISCORD_MESSAGE_LEN:
            if in_code and fence_line:
                current.append("```")
                flush()
                current.append(fence_line)
                current_len = len(fence_line) + 1
            else:
                flush()
            if line_len > MAX_DISCORD_MESSAGE_LEN:
                # hard split overly long line
                start = 0
                while start < len(line):
                    chunk = line[start : start + MAX_DISCORD_MESSAGE_LEN]
                    current.append(chunk)
                    current_len = len(chunk)
                    if current_len >= MAX_DISCORD_MESSAGE_LEN:
                        flush()
                    start += MAX_DISCORD_MESSAGE_LEN
                continue
        current.append(line)
        current_len += line_len

    if in_code and fence_line:
        current.append("```")
    flush()
    return [c for c in chunks if c]


def _find_welcome_channel(guild: discord.Guild) -> Optional[discord.abc.Messageable]:
    """
    Choose a channel where the bot can post a welcome message.
    Prefers the system channel; falls back to the first text channel with send permission.
    """
    member = guild.me
    if guild.system_channel and member:
        perms = guild.system_channel.permissions_for(member)
        if perms.send_messages:
            return guild.system_channel
    if member:
        for channel in guild.text_channels:
            perms = channel.permissions_for(member)
            if perms.send_messages:
                return channel
    return None


@tree.command(description="Ping the bot")
async def ping(interaction: discord.Interaction) -> None:
    await interaction.response.send_message("pong", ephemeral=True)


@tree.command(description="Upload a course PDF")
async def course_upload(interaction: discord.Interaction, file: discord.Attachment) -> None:
    user = interaction.user
    guild = interaction.guild
    if not guild:
        await interaction.response.send_message("Guild context required.", ephemeral=True)
        return

    await interaction.response.defer(thinking=True, ephemeral=True)
    data = await file.read()
    if not file.filename.lower().endswith(".pdf"):
        await interaction.followup.send("Only PDF uploads are allowed.", ephemeral=True)
        return
    if len(data) > MAX_UPLOAD_BYTES:
        await interaction.followup.send("File too large. Max 100 MB.", ephemeral=True)
        return
    try:
        chunk_count = await _index_pdf(
            str(guild.id),
            file.filename,
            data,
            uploader_id=str(user.id) if user else None,
            uploader_name=user.display_name if user else None,
        )
        await interaction.followup.send(
            f"Indexed {chunk_count} chunks from {file.filename}.", ephemeral=True
        )
    except Exception as exc:
        log.error("upload_failed", error=str(exc))
        await interaction.followup.send(f"Upload failed: {exc}", ephemeral=True)


@tree.command(description="List uploaded course documents")
async def docs_list(interaction: discord.Interaction) -> None:
    guild = interaction.guild
    if not guild:
        await interaction.response.send_message("Guild context required.", ephemeral=True)
        return
    await interaction.response.defer(thinking=True, ephemeral=True)
    try:
        message = _list_documents(str(guild.id))
        await interaction.followup.send(message, ephemeral=True)
    except Exception as exc:
        log.error("docs_list_failed", error=str(exc))
        await interaction.followup.send(f"Error: {exc}", ephemeral=True)


@tree.command(description="Ask with course documents only")
async def course_ask(interaction: discord.Interaction, question: str) -> None:
    guild = interaction.guild
    if not guild:
        await interaction.response.send_message("Guild context required.", ephemeral=True)
        return
    await interaction.response.defer(thinking=True)
    try:
        answer = await _answer_course_question(str(guild.id), question, guild.name)
        await _send_message(interaction, answer)
    except Exception as exc:
        log.error("course_ask_failed", error=str(exc))
        await interaction.followup.send(f"Error: {exc}", ephemeral=True)


@tree.command(description="Ask the assistant (uses course context when relevant)")
async def ask(interaction: discord.Interaction, question: str) -> None:
    guild = interaction.guild
    if not guild:
        await interaction.response.send_message("Guild context required.", ephemeral=True)
        return
    await interaction.response.defer(thinking=True)
    try:
        answer = await _answer_general_question(str(guild.id), question, guild.name)
        await _send_message(interaction, answer)
    except Exception as exc:
        log.error("ask_failed", error=str(exc))
        await interaction.followup.send(f"Error: {exc}", ephemeral=True)


@tree.command(description="Set course context/instructions")
async def setup(interaction: discord.Interaction, context: str) -> None:
    user = interaction.user
    guild = interaction.guild
    if not guild:
        await interaction.response.send_message("Guild context required.", ephemeral=True)
        return
    await interaction.response.defer(thinking=True, ephemeral=True)
    try:
        metadata_store.set_course_context(
            course_id=str(guild.id),
            content=context,
            updated_at=datetime.utcnow().isoformat() + "Z",
            setter_id=str(user.id) if user else None,
            setter_name=user.display_name if user else None,
        )
        await interaction.followup.send("Saved course context.", ephemeral=True)
    except Exception as exc:
        log.error("setup_failed", error=str(exc))
        await interaction.followup.send(f"Error: {exc}", ephemeral=True)


@client.event
async def on_ready() -> None:
    global _animation_ran
    if not _animation_ran:
        await _run_startup_animation()
        _animation_ran = True
    # Sync commands per guild for faster propagation than global sync
    for guild in client.guilds:
        await tree.sync(guild=discord.Object(id=guild.id))
        log.info("commands_synced", guild_id=str(guild.id))
    await tree.sync()  # keep global in sync as a fallback
    log.info("bot_ready", user=str(client.user), guilds=len(client.guilds))


@client.event
async def on_guild_join(guild: discord.Guild) -> None:
    channel = _find_welcome_channel(guild)
    if not channel:
        log.warning("welcome_channel_not_found", guild_id=str(guild.id))
        return
    instructions = (
        "Hi, I'm Rufus. Here's how to get started:\n"
        "- /course upload — add a PDF\n"
        "- /setup \"course context\" — add syllabus-style instructions for better answers\n"
        "- /docs list — see what has been indexed\n"
        "- /course_ask \"question\" — answer strictly from indexed docs\n"
        "- /ask \"question\" — general assistant that uses course context/docs when relevant\n"
        "Need help? Check .env for OLLAMA/Discord settings and make sure the bot can send messages here."
    )
    try:
        await channel.send(instructions)
        log.info("welcome_sent", guild_id=str(guild.id), channel_id=str(channel.id))
    except Exception as exc:  # pragma: no cover - network failures
        log.error("welcome_failed", guild_id=str(guild.id), error=str(exc))


async def _run_startup_animation() -> None:
    accent = "\033[1;38;5;213m"
    secondary = "\033[38;5;81m"
    reset = "\033[0m"

    # Optional figlet banner; fall back to a compact header if unavailable.
    try:  # pragma: no cover - cosmetic
        import pyfiglet  # type: ignore

        banner = pyfiglet.figlet_format("Rufus Bot", font="slant").rstrip("\n")
    except Exception:
        banner = None

    spinner = ["|", "/", "-", "\\"]
    bars = [
        "[=         ]",
        "[===       ]",
        "[=====     ]",
        "[=======   ]",
        "[========= ]",
        "[##########]",
    ]
    messages = [
        "Initializing",
        "Loading embeddings",
        "Indexing cache",
        "Warming up LLM",
        "Syncing commands",
        "Ready",
    ]

    frames: list[str] = []
    for i, bar in enumerate(bars):
        spin = spinner[i % len(spinner)]
        status = messages[i]
        header_lines = [
            f"{accent}{status}{reset}",
            f"{secondary}{bar}  {spin}{reset}",
        ]
        if banner:
            header_lines.insert(0, f"{accent}{banner}{reset}")
        frames.append("\n".join(header_lines))

    for frame in frames:
        print("\033[2J\033[H", end="")  # clear-ish for most terminals
        print(frame)
        await asyncio.sleep(0.4)


def run() -> None:
    async def runner() -> None:
        console_task = asyncio.create_task(_console_input_loop())
        try:
            await client.start(settings.discord_token)
        finally:
            console_task.cancel()
            with suppress(asyncio.CancelledError):
                await console_task

    asyncio.run(runner())


async def _console_input_loop() -> None:
    """
    Simple console controller when running locally.
    Commands:
      help  - show commands
      quit  - stop the bot
      ping  - print a heartbeat
    """

    help_text = "Console commands: help | quit | ping"
    print(help_text)
    while True:
        try:
            line = await asyncio.to_thread(sys.stdin.readline)
        except Exception:
            return
        if not line:
            return
        cmd = line.strip().lower()
        if cmd in ("quit", "exit", "q"):
            print("Shutting down bot...")
            await client.close()
            return
        if cmd in ("help", "?"):
            print(help_text)
            continue
        if cmd == "ping":
            print("pong")
            continue
        if cmd:
            print(f"Unknown command: {cmd} (try 'help')")


if __name__ == "__main__":
    run()
