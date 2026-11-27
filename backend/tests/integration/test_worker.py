from __future__ import annotations

import io

from pypdf import PdfWriter
from sqlalchemy import select

from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.workers.ingestion_worker import IngestionWorker


def make_worker(app) -> IngestionWorker:
    return IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=app.state.vectorstore,
        storage=app.state.storage,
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


async def test_worker_processes_queued_job(client, app, pdf_factory) -> None:
    document_id = await _upload(
        client,
        pdf_factory(["Supply chain disruption is the largest risk this quarter."]),
        "risk.pdf",
    )
    worker = make_worker(app)

    assert await worker._process_next() is True
    assert await worker._process_next() is False

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "ready"
    assert detail.json()["chunk_count"] >= 1

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.SUCCEEDED
    assert jobs[0].stage == "done"
    assert jobs[0].attempts == 1


async def test_worker_marks_failed_job(client, app) -> None:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    document_id = await _upload(client, buffer.getvalue(), "blank.pdf")

    worker = make_worker(app)
    assert await worker._process_next() is True

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "failed"
    assert detail.json()["error_code"] == "pdf_no_text"

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "pdf_no_text"


async def test_reconcile_requeues_interrupted_jobs(client, app, pdf_factory) -> None:
    await _upload(client, pdf_factory(["A page of text that can be indexed."]), "a.pdf")
    jobs = await _jobs(app)

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        job.status = JobStatus.RUNNING
        job.attempts = 1
        await session.commit()

    worker = make_worker(app)
    await worker._reconcile()

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        assert job.status == JobStatus.QUEUED
        document = await session.get(Document, job.document_id)
        assert document is not None
        assert document.status == DocumentStatus.QUEUED


async def test_reconcile_fails_jobs_past_retry_limit(client, app, pdf_factory) -> None:
    await _upload(client, pdf_factory(["Another page of indexable text."]), "b.pdf")
    jobs = await _jobs(app)

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        job.status = JobStatus.RUNNING
        job.attempts = app.state.settings.ingestion_max_attempts
        await session.commit()

    worker = make_worker(app)
    await worker._reconcile()

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert job.error_code == "ingestion_failed"


async def test_worker_start_and_stop(app) -> None:
    worker = make_worker(app)
    await worker.start()
    assert worker._task is not None
    await worker.stop()
    assert worker._task is None
