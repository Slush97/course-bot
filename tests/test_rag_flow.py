import numpy as np
import pytest

from core.embedder import FakeEmbedder
from core.index import CourseIndex
from core.llm_client.ollama_client import FakeLLM
from core.models import Chunk
from core.rag import build_general_prompt, build_prompt


def test_course_index_add_and_search(tmp_path) -> None:
    idx = CourseIndex("course1", tmp_path, dim=4).load()
    chunks = [
        Chunk(
            id="c1",
            course_id="course1",
            document_id="doc",
            page_start=1,
            page_end=1,
            text="grading policy includes homework",
        ),
        Chunk(
            id="c2",
            course_id="course1",
            document_id="doc",
            page_start=2,
            page_end=2,
            text="office hours are on Monday",
        ),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype="float32",
    )
    idx.add(embeddings, chunks)

    query = np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32")
    results = idx.search(query, k=1)
    assert results
    assert results[0].id == "c1"


@pytest.mark.asyncio
async def test_fake_embedder_and_llm() -> None:
    embedder = FakeEmbedder(dim=3)
    vectors = await embedder.embed(["hello world"])
    assert vectors.shape == (1, 3)
    llm = FakeLLM(response="answer")
    result = await llm.generate("prompt")
    assert result == "answer"


def test_prompt_includes_context() -> None:
    chunk = Chunk(
        id="c1",
        course_id="course1",
        document_id="doc",
        page_start=1,
        page_end=1,
        text="grading policy includes homework",
    )
    prompt = build_prompt("What is grading policy?", [chunk], "CS101")
    assert "grading policy includes homework" in prompt
    assert "CS101" in prompt


def test_general_prompt_is_flexible() -> None:
    chunk = Chunk(
        id="c1",
        course_id="course1",
        document_id="doc",
        page_start=1,
        page_end=1,
        text="grading policy includes homework",
    )
    prompt = build_general_prompt(
        "How do I write a for loop?",
        [chunk],
        course_name="CS101",
        course_context="Use concise answers.",
    )
    assert "Use concise answers." in prompt
    assert "Use only the provided context" not in prompt
