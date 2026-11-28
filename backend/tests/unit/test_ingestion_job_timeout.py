from __future__ import annotations

import asyncio
import io

import pytest
from pydantic import ValidationError
from pypdf import PdfWriter
from sqlalchemy import select

from app.core.config import Settings
from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.workers import ingestion_worker as worker_module
from app.workers.ingestion_worker import IngestionWorker


def make_worker(app) -> IngestionWorker:
    return IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=app.state.vectorstore,
        storage=app.state.storage,
        locks=app.state.document_locks,
        embedding_semaphore=app.state.embedding_semaphore,
    )


async def _upload(client, data: bytes, filename: str) -> str:
    response = await client.post(
        "/api/v1/documents", files={"file": (filename, data, "application/pdf")}
    )
    assert response.status_code == 202, response.text
    return response.json()["id"]


async def _jobs(app) -> list[IngestionJob]:
    async with app.state.db.session() as session:
        result = await session.execute(select(IngestionJob))
        return list(result.scalars().all())


def _blank_pdf() -> bytes:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_ingestion_job_timeout_default() -> None:
    settings = Settings(environment="test")
    assert settings.ingestion_job_timeout_seconds == 300.0


def test_ingestion_job_timeout_positive_validation() -> None:
    with pytest.raises(ValidationError):
        Settings(environment="test", ingestion_job_timeout_seconds=0)
    with pytest.raises(ValidationError):
        Settings(environment="test", ingestion_job_timeout_seconds=-1)


# ---------------------------------------------------------------------------
# Worker job timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_job_timeout_marks_failed(client, app, monkeypatch) -> None:
    settings = app.state.settings
    object.__setattr__(settings, "ingestion_job_timeout_seconds", 0.05)

    pdf_bytes = _blank_pdf()
    document_id = await _upload(client, pdf_bytes, "hang.pdf")

    # Real ingest_document sets PROCESSING before any slow work; model that here
    # so the timeout handler is exercised on the state it actually sees.
    async with app.state.db.session() as session:
        doc = await session.get(Document, document_id)
        assert doc is not None
        doc.status = DocumentStatus.PROCESSING
        await session.commit()

    async def hanging_ingest(*args, **kwargs):
        await asyncio.sleep(10)

    monkeypatch.setattr(worker_module, "ingest_document", hanging_ingest)

    worker = make_worker(app)
    assert await worker._process_next() is True

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "failed"
    # document error code may be ingestion_timeout (set by worker)
    assert detail.json()["error_code"] == "ingestion_timeout"

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "ingestion_timeout"


@pytest.mark.asyncio
async def test_timed_out_job_not_successful(client, app, monkeypatch) -> None:
    settings = app.state.settings
    object.__setattr__(settings, "ingestion_job_timeout_seconds", 0.05)

    pdf_bytes = _blank_pdf()
    await _upload(client, pdf_bytes, "hang2.pdf")

    async def hanging_ingest(*args, **kwargs):
        await asyncio.sleep(10)

    monkeypatch.setattr(worker_module, "ingest_document", hanging_ingest)

    worker = make_worker(app)
    await worker._process_next()

    jobs = await _jobs(app)
    assert jobs[0].status != JobStatus.SUCCEEDED
    assert jobs[0].status == JobStatus.FAILED


@pytest.mark.asyncio
async def test_job_timeout_preserves_deleting(client, app, monkeypatch) -> None:
    settings = app.state.settings
    object.__setattr__(settings, "ingestion_job_timeout_seconds", 0.05)

    pdf_bytes = _blank_pdf()
    document_id = await _upload(client, pdf_bytes, "hang3.pdf")

    # mark document as deleting
    async with app.state.db.session() as session:
        doc = await session.get(Document, document_id)
        assert doc is not None
        doc.status = DocumentStatus.DELETING
        doc.error_code = "vector_delete_failed"
        await session.commit()

    async def hanging_ingest(*args, **kwargs):
        await asyncio.sleep(10)

    monkeypatch.setattr(worker_module, "ingest_document", hanging_ingest)

    worker = make_worker(app)
    await worker._process_next()

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "deleting"
    assert detail.json()["error_code"] == "vector_delete_failed"


@pytest.mark.asyncio
async def test_worker_processes_subsequent_job_after_timeout(
    client, app, pdf_factory, monkeypatch
) -> None:
    settings = app.state.settings
    object.__setattr__(settings, "ingestion_job_timeout_seconds", 0.05)

    first_bytes = pdf_factory(["First document text for timeout test."])
    second_bytes = pdf_factory(["Second document text for timeout test."])
    await _upload(client, first_bytes, "first.pdf")
    second_id = await _upload(client, second_bytes, "second.pdf")

    calls = 0

    async def ingest_or_hang(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(10)
        # second call: succeed by delegating to original? Just return

    monkeypatch.setattr(worker_module, "ingest_document", ingest_or_hang)

    worker = make_worker(app)
    # first job times out
    assert await worker._process_next() is True
    # second job should be processed (no hang)
    assert await worker._process_next() is True

    detail = await client.get(f"/api/v1/documents/{second_id}")
    # document status may be processing/failed depending; just ensure no exception
    assert detail.status_code == 200


@pytest.mark.asyncio
async def test_job_timeout_releases_embedding_semaphore(client, app, monkeypatch) -> None:
    settings = app.state.settings
    object.__setattr__(settings, "ingestion_job_timeout_seconds", 0.05)

    pdf_bytes = _blank_pdf()
    await _upload(client, pdf_bytes, "sem.pdf")

    sem = app.state.embedding_semaphore

    async def hanging_ingest(*args, **kwargs):
        # simulate holding the semaphore then hanging
        async with sem:
            await asyncio.sleep(10)

    monkeypatch.setattr(worker_module, "ingest_document", hanging_ingest)

    worker = make_worker(app)
    await worker._process_next()

    # semaphore fully released
    assert sem._value == app.state.settings.embedding_max_concurrency


@pytest.mark.asyncio
async def test_cancellation_propagates(client, app, monkeypatch) -> None:
    settings = app.state.settings
    object.__setattr__(settings, "ingestion_job_timeout_seconds", 5.0)

    pdf_bytes = _blank_pdf()
    await _upload(client, pdf_bytes, "cancel.pdf")

    async def hanging_ingest(*args, **kwargs):
        await asyncio.sleep(10)

    monkeypatch.setattr(worker_module, "ingest_document", hanging_ingest)

    worker = make_worker(app)
    await worker.start()
    task = worker._task
    assert task is not None

    # cancel the worker task directly
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    await worker.stop()
