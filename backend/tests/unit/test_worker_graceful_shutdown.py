from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, cast

import pytest
from sqlalchemy import select

from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.integrations.vectorstore import VectorStore
from app.workers import ingestion_worker as worker_module
from app.workers.ingestion_worker import IngestionWorker

_TEXT = (
    "Operational risk review identifies supplier delays and inventory pressure. "
    "The procurement team is evaluating alternate vendors for the next quarter."
)
_TEXT_2 = (
    "Demand planning improved after the new forecasting model was introduced. "
    "Finance approved the revised budget for regional sales promotions."
)


def make_worker(app, *, vectorstore: VectorStore | None = None) -> IngestionWorker:
    return IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=vectorstore if vectorstore is not None else app.state.vectorstore,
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


async def _jobs_by_document(app) -> dict[str, IngestionJob]:
    async with app.state.db.session() as session:
        result = await session.execute(select(IngestionJob))
        return {job.document_id: job for job in result.scalars().all()}


async def _document(app, document_id: str) -> Document | None:
    async with app.state.db.session() as session:
        return await session.get(Document, document_id)


async def _wait_until(predicate, *, limit: float = 5.0) -> None:
    deadline = time.monotonic() + limit
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition was not met before the deadline")
        await asyncio.sleep(0.01)


class GatedAsyncStore:
    """Async fake that gates only the first upsert."""

    def __init__(self) -> None:
        self.upsert_doc_ids: list[str] = []
        self.delete_doc_ids: list[str] = []
        self.first_started = asyncio.Event()
        self.first_release = asyncio.Event()

    async def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        document_id = ids[0].split(":", 1)[0]
        self.upsert_doc_ids.append(document_id)
        if len(self.upsert_doc_ids) == 1:
            self.first_started.set()
            await self.first_release.wait()

    async def delete_document(self, document_id: str) -> None:
        self.delete_doc_ids.append(document_id)


class ThreadedCollection:
    """Fake Chroma collection executed through the real VectorStore thread path."""

    def __init__(self) -> None:
        self.upsert_started = threading.Event()
        self.upsert_release = threading.Event()
        self.upsert_finished = threading.Event()
        self.upsert_finished_at: float | None = None
        self.delete_times: list[float] = []
        self.stored: set[str] = set()
        self._guard = threading.Lock()

    def upsert(self, *, ids, documents, metadatas, embeddings) -> None:
        self.upsert_started.set()
        if not self.upsert_release.wait(timeout=30):
            raise RuntimeError("upsert release was never signalled")
        with self._guard:
            self.stored.update(ids)
            self.upsert_finished_at = time.monotonic()
        self.upsert_finished.set()

    def delete(self, where) -> None:
        document_id = where["document_id"]
        with self._guard:
            self.stored = {item for item in self.stored if not item.startswith(f"{document_id}:")}
            self.delete_times.append(time.monotonic())


def _threaded_store(collection: ThreadedCollection) -> VectorStore:
    store = object.__new__(VectorStore)
    store._collection = collection  # type: ignore[assignment]
    return store


async def _wait_thread_event(event: threading.Event, limit: float = 5.0) -> None:
    deadline = time.monotonic() + limit
    while not event.is_set():
        if time.monotonic() > deadline:
            raise AssertionError("thread event was not set in time")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_stop_when_idle_is_prompt_and_idempotent(app) -> None:
    worker = make_worker(app)
    await worker.start()
    task = worker._task
    assert task is not None

    await asyncio.wait_for(worker.stop(), timeout=1)
    assert task.done()
    assert worker._task is None

    # Repeated calls after the task is gone are harmless.
    await asyncio.wait_for(worker.stop(), timeout=1)
    assert worker._task is None


@pytest.mark.asyncio
async def test_stop_lets_active_job_finish_and_does_not_start_next(
    client, app, pdf_factory
) -> None:
    first_id = await _upload(client, pdf_factory([_TEXT]), "active.pdf")
    second_id = await _upload(client, pdf_factory([_TEXT_2]), "queued.pdf")
    store = GatedAsyncStore()
    worker = make_worker(app, vectorstore=cast(VectorStore, store))

    await worker.start()
    await asyncio.wait_for(store.first_started.wait(), timeout=10)

    stop_task = asyncio.create_task(worker.stop())
    await _wait_until(lambda: worker._stopping, limit=2)
    assert not stop_task.done()

    store.first_release.set()
    await asyncio.wait_for(stop_task, timeout=10)

    jobs = await _jobs_by_document(app)
    assert jobs[first_id].status == JobStatus.SUCCEEDED
    assert jobs[second_id].status == JobStatus.QUEUED

    first = await _document(app, first_id)
    second = await _document(app, second_id)
    assert first is not None and first.status == DocumentStatus.READY
    assert second is not None and second.status == DocumentStatus.QUEUED
    assert store.upsert_doc_ids == [first_id], "shutdown started an additional queued job"


@pytest.mark.asyncio
async def test_stop_after_completed_job_keeps_ready_status(client, app, pdf_factory) -> None:
    document_id = await _upload(client, pdf_factory([_TEXT]), "completed.pdf")
    store = GatedAsyncStore()
    store.first_release.set()
    worker = make_worker(app, vectorstore=cast(VectorStore, store))

    await worker.start()
    for _ in range(500):
        jobs = await _jobs_by_document(app)
        if jobs[document_id].status == JobStatus.SUCCEEDED:
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("job did not succeed before shutdown")

    await worker.stop()

    jobs = await _jobs_by_document(app)
    document = await _document(app, document_id)
    assert jobs[document_id].status == JobStatus.SUCCEEDED
    assert jobs[document_id].error_code is None
    assert document is not None
    assert document.status == DocumentStatus.READY


@pytest.mark.asyncio
async def test_shutdown_timeout_cancels_blocked_upsert_and_reconciles(
    client, app, pdf_factory, monkeypatch
) -> None:
    monkeypatch.setattr(worker_module, "GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS", 0.2)
    document_id = await _upload(client, pdf_factory([_TEXT]), "shutdown-upsert.pdf")
    collection = ThreadedCollection()
    store = _threaded_store(collection)
    worker = make_worker(app, vectorstore=store)

    await worker.start()
    await _wait_thread_event(collection.upsert_started)
    task = worker._task
    assert task is not None
    assert len(collection.delete_times) == 1, "expected the pre-upsert replace only"

    stop_task = asyncio.create_task(worker.stop())
    await _wait_until(lambda: task.cancelling() > 0, limit=5)
    assert not task.done()
    assert not collection.upsert_finished.is_set()

    acquired = asyncio.Event()
    cleanup_done_before_lock: list[bool] = []

    async def try_lock() -> None:
        async with app.state.document_locks.hold(document_id):
            cleanup_done_before_lock.append(len(collection.delete_times) >= 2)
            acquired.set()

    lock_task = asyncio.create_task(try_lock())
    await asyncio.sleep(0)  # allow the competing acquisition to reach the lock
    assert not acquired.is_set(), "lock was released while the upsert thread was still running"

    collection.upsert_release.set()
    await asyncio.wait_for(stop_task, timeout=10)
    await _wait_thread_event(collection.upsert_finished)
    await asyncio.wait_for(lock_task, timeout=5)

    assert collection.upsert_finished_at is not None
    assert cleanup_done_before_lock == [True]
    assert len(collection.delete_times) == 2, "expected pre-upsert replace + cancellation cleanup"
    assert max(collection.delete_times) >= collection.upsert_finished_at
    assert collection.stored == set()
    assert task.done()
    assert worker._task is None

    jobs = await _jobs_by_document(app)
    document = await _document(app, document_id)
    assert jobs[document_id].status == JobStatus.RUNNING
    assert document is not None and document.status == DocumentStatus.PROCESSING

    # Simulate process restart: reconciliation must recover the interrupted job.
    await make_worker(app, vectorstore=store)._reconcile()
    jobs = await _jobs_by_document(app)
    document = await _document(app, document_id)
    assert jobs[document_id].status == JobStatus.QUEUED
    assert document is not None and document.status == DocumentStatus.QUEUED


@pytest.mark.asyncio
async def test_repeated_concurrent_stop_calls_are_safe(app) -> None:
    worker = make_worker(app)
    await worker.start()
    task = worker._task
    assert task is not None

    results = await asyncio.wait_for(
        asyncio.gather(worker.stop(), worker.stop(), worker.stop()), timeout=5
    )
    assert results == [None, None, None]
    assert task.done()
    assert worker._task is None
