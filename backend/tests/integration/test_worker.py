from __future__ import annotations

import asyncio
import io

import pytest
from pypdf import PdfWriter
from sqlalchemy import select

from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.workers import ingestion_worker as worker_module
from app.workers.ingestion_worker import IngestionWorker
from tests.conftest import upload_and_ingest


def make_worker(app) -> IngestionWorker:
    return IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=app.state.vectorstore,
        storage=app.state.storage,
        locks=app.state.document_locks,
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


async def test_reconcile_preserves_deleting_tombstone(client, app, pdf_factory) -> None:
    document_id = await _upload(
        client, pdf_factory(["A page of text for a tombstone."]), "tombstone.pdf"
    )
    jobs = await _jobs(app)

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        job.status = JobStatus.RUNNING
        job.attempts = 1
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.DELETING
        document.error_code = "vector_delete_failed"
        await session.commit()

    await make_worker(app)._reconcile()

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        assert job.status == JobStatus.QUEUED
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.DELETING
        assert document.error_code == "vector_delete_failed"


async def test_retry_limit_preserves_deleting_tombstone(client, app, pdf_factory) -> None:
    document_id = await _upload(
        client, pdf_factory(["Another page of text for a tombstone."]), "limit.pdf"
    )
    jobs = await _jobs(app)

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        job.status = JobStatus.QUEUED
        job.attempts = app.state.settings.ingestion_max_attempts
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.DELETING
        document.error_code = "storage_delete_failed"
        await session.commit()

    worker = make_worker(app)
    assert await worker._process_next() is True

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "ingestion_failed"
    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "deleting"
    assert detail.json()["error_code"] == "storage_delete_failed"


async def test_queued_job_does_not_resurrect_deleting_document(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(
        client,
        app,
        pdf_factory(["This indexed document is tombstoned before its queued job runs."]),
        filename="queued-tombstone.pdf",
    )
    assert await app.state.vectorstore.count() >= 1
    jobs = await _jobs(app)

    async with app.state.db.session() as session:
        job = await session.get(IngestionJob, jobs[0].id)
        assert job is not None
        job.status = JobStatus.QUEUED
        job.attempts = 0
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.DELETING
        document.error_code = "vector_delete_failed"
        await session.commit()

    worker = make_worker(app)
    assert await worker._process_next() is True

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "deleting"
    assert detail.json()["error_code"] == "vector_delete_failed"
    assert await app.state.vectorstore.count() == 0
    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "document_deleted"


async def test_reconcile_deletions_still_cleans_tombstones(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(
        client,
        app,
        pdf_factory(["Cleanup still runs for this tombstone."]),
        filename="cleanup.pdf",
    )
    async with app.state.db.session() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.DELETING
        path = document.storage_path
        await session.commit()

    await make_worker(app)._reconcile_deletions()

    assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404
    assert await app.state.vectorstore.count() == 0
    assert path is not None
    assert not app.state.storage.path(path).exists()


async def test_reconcile_deletions_continues_after_unexpected_failure(
    client, app, monkeypatch, pdf_factory
) -> None:
    first_id = await upload_and_ingest(
        client,
        app,
        pdf_factory(["First tombstone in reconciliation order."]),
        filename="first.pdf",
    )
    second_id = await upload_and_ingest(
        client,
        app,
        pdf_factory(["Second tombstone in reconciliation order."]),
        filename="second.pdf",
    )
    async with app.state.db.session() as session:
        for document_id in (first_id, second_id):
            document = await session.get(Document, document_id)
            assert document is not None
            document.status = DocumentStatus.DELETING
        await session.commit()

    async with app.state.db.session() as session:
        result = await session.execute(
            select(Document.id).where(Document.status == DocumentStatus.DELETING)
        )
        ordered_ids = list(result.scalars().all())
    assert set(ordered_ids) == {first_id, second_id}

    failing_id = ordered_ids[0]
    original_cleanup = worker_module.cleanup_document
    calls: list[str] = []

    async def flaky_cleanup(*, document_id, db, storage, vectorstore) -> bool:
        calls.append(document_id)
        if document_id == failing_id:
            raise RuntimeError("simulated unexpected cleanup failure")
        return await original_cleanup(
            document_id=document_id,
            db=db,
            storage=storage,
            vectorstore=vectorstore,
        )

    monkeypatch.setattr(worker_module, "cleanup_document", flaky_cleanup)

    await make_worker(app)._reconcile_deletions()

    assert calls == ordered_ids
    failed_detail = await client.get(f"/api/v1/documents/{failing_id}")
    assert failed_detail.status_code == 200
    assert failed_detail.json()["status"] == "deleting"
    assert (await client.get(f"/api/v1/documents/{ordered_ids[1]}")).status_code == 404


async def test_worker_loop_survives_unexpected_job_error(
    client, app, monkeypatch, pdf_factory
) -> None:
    worker = make_worker(app)
    original_process_next = worker._process_next
    calls = 0

    async def flaky_process_next() -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("simulated unexpected job error")
        return await original_process_next()

    monkeypatch.setattr(worker, "_process_next", flaky_process_next)
    await worker.start()

    try:
        document_id = await _upload(
            client,
            pdf_factory(["The worker recovers after an unexpected processing error."]),
            "recovery.pdf",
        )

        async def wait_for_recovery() -> None:
            for _ in range(100):
                detail = await client.get(f"/api/v1/documents/{document_id}")
                if detail.status_code == 200 and detail.json()["status"] == "ready":
                    return
                worker.notify()
                await asyncio.sleep(0.05)
            raise AssertionError(f"worker did not recover; _process_next calls={calls}")

        await asyncio.wait_for(wait_for_recovery(), timeout=10)
        assert calls >= 2
        assert worker._task is not None
        assert not worker._task.done()
    finally:
        await worker.stop()


async def test_worker_cancellation_exits_promptly(app) -> None:
    worker = make_worker(app)
    await worker.start()
    task = worker._task
    assert task is not None

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    await worker.stop()
