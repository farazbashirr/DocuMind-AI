from __future__ import annotations

import hashlib
import math
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from fpdf import FPDF
from httpx import ASGITransport, AsyncClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, AIMessageChunk

from app.core.config import Settings
from app.main import create_app
from app.services.ingestion import ingest_document

DIMENSIONS = 32


def _vector(text: str) -> list[float]:
    """Deterministic hashed bag-of-words embedding for offline tests."""
    vector = [0.0] * DIMENSIONS
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % DIMENSIONS
        sign = 1.0 if digest[4] % 2 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return _vector(text)


class FakeLLM:
    def __init__(self, answer: str = "Supply chain disruption is the main risk [1].") -> None:
        self.answer = answer
        self.calls = 0

    async def ainvoke(self, messages: list[object]) -> AIMessage:
        self.calls += 1
        return AIMessage(
            content=self.answer,
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 12,
                "total_tokens": 132,
            },
        )

    async def astream(self, messages: list[object]) -> AsyncIterator[AIMessageChunk]:
        self.calls += 1
        words = self.answer.split(" ")
        for index, word in enumerate(words):
            suffix = " " if index < len(words) - 1 else ""
            yield AIMessageChunk(content=word + suffix)
        yield AIMessageChunk(
            content="",
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 12,
                "total_tokens": 132,
            },
        )


@pytest.fixture
def settings_factory(tmp_path: Path):
    def _make(**overrides: object) -> Settings:
        values: dict[str, object] = {
            "environment": "test",
            "data_dir": tmp_path / "data",
            "database_url": f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}",
            "openai_api_key": "test-key",
            "google_api_key": "test-key",
            "embedding_dimensions": DIMENSIONS,
            "worker_enabled": False,
            "rate_limit_enabled": False,
            "chroma_mode": "ephemeral",
            "log_json": False,
            "retrieval_score_threshold": 0.0,
            "min_chunk_tokens": 5,
            "chroma_collection": f"test_{uuid.uuid4().hex}",
        }
        values.update(overrides)
        return Settings(**values)  # type: ignore[arg-type]

    return _make


@pytest.fixture
def settings(settings_factory) -> Settings:
    return settings_factory()


@asynccontextmanager
async def app_client(settings: Settings) -> AsyncIterator[tuple[object, AsyncClient]]:
    application = create_app(settings, embeddings=FakeEmbeddings(), llm=FakeLLM())
    async with LifespanManager(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield application, client


@pytest_asyncio.fixture
async def app(settings: Settings):
    application = create_app(settings, embeddings=FakeEmbeddings(), llm=FakeLLM())
    async with LifespanManager(application):
        yield application


@pytest_asyncio.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


@pytest.fixture
def pdf_factory(tmp_path: Path):
    def _make(pages: list[str], name: str | None = None) -> bytes:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        for text in pages:
            pdf.add_page()
            pdf.set_font("Helvetica", size=12)
            pdf.multi_cell(0, 8, text)
        path = tmp_path / (name or f"{uuid.uuid4().hex}.pdf")
        pdf.output(str(path))
        return path.read_bytes()

    return _make


async def upload_and_ingest(
    client: AsyncClient,
    app,
    pdf_bytes: bytes,
    *,
    filename: str = "sample.pdf",
) -> str:
    response = await client.post(
        "/api/v1/documents",
        files={"file": (filename, pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 202, response.text
    document_id = response.json()["id"]
    await ingest_document(
        document_id=document_id,
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=app.state.vectorstore,
        storage=app.state.storage,
        locks=app.state.document_locks,
    )
    return document_id
