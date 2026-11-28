from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, cast

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import select

from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.integrations.vectorstore import VectorStore
from app.services import ingestion as ingestion_module
from app.services.ingestion import ingest_document
from app.workers.ingestion_worker import IngestionWorker

_PAGE_TEXT = (
    "Supply chain disruption remains the primary operational risk this quarter. "
    "Several suppliers reported delayed shipments after the port congestion eased. "
    "The procurement team is reviewing alternate vendors and revising safety stock."
)
_PAGE_TEXT_2 = (
    "Demand forecasting accuracy improved after the new model was deployed. "
    "Regional sales teams supplied additional context for seasonal promotions. "
    "Finance approved the updated budget for the coming fiscal year."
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


async def _document(app, document_id: str) -> Document | None:
    async with app.state.db.session() as session:
        return await session.get(Document, document_id)


async def _jobs(app) -> list[IngestionJob]:
    async with app.state.db.session() as session:
        result = await session.execute(select(IngestionJob))
        return list(result.scalars().all())


async def _set_document_status(
    app,
    document_id: str,
    status: DocumentStatus,
    *,
    error_code: str | None = None,
) -> None:
    async with app.state.db.session() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = status
        document.error_code = error_code
        await session.commit()


async def _ingest(app, document_id: str, store: VectorStore) -> None:
    await ingest_document(
        document_id=document_id,
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=store,
        storage=app.state.storage,
        locks=app.state.document_locks,
        embedding_semaphore=app.state.embedding_semaphore,
    )


class GatedEmbeddings(Embeddings):
    """Blocks the first embedding batch so cancellation can land before any write."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        return []

    def embed_query(self, text: str) -> list[float]:  # pragma: no cover
        return []

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.started.set()
        await asyncio.sleep(30)
        return [[0.0] * 32 for _ in texts]


class AsyncVectorStore:
    """Deterministic async fake with gates for batch and cleanup checkpoints."""

    def __init__(
        self,
        *,
        gate_second_batch: bool = False,
        gate_cleanup: bool = False,
        fail_cleanup: bool = False,
        cancel_on_second_batch: Callable[[], Awaitable[None]] | None = None,
        after_first_batch: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.stored: set[str] = set()
        self.upsert_calls = 0
        self.delete_calls = 0
        self.gate_second_batch = gate_second_batch
        self.gate_cleanup = gate_cleanup
        self.fail_cleanup = fail_cleanup
        self.cancel_on_second_batch = cancel_on_second_batch
        self.after_first_batch = after_first_batch
        self.second_batch_started = asyncio.Event()
        self.second_batch_release = asyncio.Event()
        self.cleanup_started = asyncio.Event()
        self.cleanup_finished = asyncio.Event()
        self.cleanup_release = asyncio.Event()

    async def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self.upsert_calls += 1
        if self.upsert_calls == 2:
            self.second_batch_started.set()
            if self.cancel_on_second_batch is not None:
                await self.cancel_on_second_batch()
            if self.gate_second_batch:
                await self.second_batch_release.wait()
        self.stored.update(ids)
        if self.upsert_calls == 1 and self.after_first_batch is not None:
            await self.after_first_batch()

    async def delete_document(self, document_id: str) -> None:
        self.delete_calls += 1
        if self.delete_calls > 1:
            self.cleanup_started.set()
            if self.gate_cleanup:
                await self.cleanup_release.wait()
            self.cleanup_finished.set()
            if self.fail_cleanup:
                raise RuntimeError("cleanup delete failed")
        self.stored = {item for item in self.stored if not item.startswith(f"{document_id}:")}


class BlockingCollection:
    """Fake Chroma collection executed through the real VectorStore thread path."""

    def __init__(self) -> None:
        self.upsert_started = threading.Event()
        self.upsert_release = threading.Event()
        self.upsert_finished = threading.Event()
        self.upsert_finished_at: float | None = None
        self.delete_times: list[float] = []
        self.stored: set[str] = set()
        self._guard = threading.Lock()
        self._upsert_calls = 0

    def upsert(self, *, ids, embeddings, documents, metadatas) -> None:
        with self._guard:
            self._upsert_calls += 1
            call = self._upsert_calls
        self.upsert_started.set()
        if call == 1 and not self.upsert_release.wait(timeout=30):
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


def _real_thread_store(collection: BlockingCollection) -> VectorStore:
    store = object.__new__(VectorStore)
    store._collection = collection  # type: ignore[assignment]
    return store


async def _wait_thread_event(event: threading.Event, limit: float = 5.0) -> None:
    deadline = time.monotonic() + limit
    while not event.is_set():
        if time.monotonic() > deadline:
            raise AssertionError("threading.Event was not set in time")
        await asyncio.sleep(0.01)


async def _upload_two_batch_document(app, client, pdf_factory, filename: str) -> str:
    object.__setattr__(app.state.settings, "embedding_batch_size", 1)
    return await _upload(
        client,
        pdf_factory([_PAGE_TEXT, _PAGE_TEXT_2]),
        filename,
    )


# ---------------------------------------------------------------------------
# Cancellation path audit / regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_before_first_successful_batch_does_not_clean(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 30.0)
    document_id = await _upload_two_batch_document(app, client, pdf_factory, "before.pdf")
    embeddings = GatedEmbeddings()
    store = AsyncVectorStore()
    worker = IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=embeddings,
        vectorstore=cast(VectorStore, store),
        storage=app.state.storage,
        locks=app.state.document_locks,
        embedding_semaphore=app.state.embedding_semaphore,
    )

    task = asyncio.create_task(worker._process_next())
    await asyncio.wait_for(embeddings.started.wait(), timeout=10)
    cancel_started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)
    # No vector write is in flight, so cancellation must stay immediate.
    assert time.monotonic() - cancel_started < 1.0

    assert store.upsert_calls == 0
    assert store.delete_calls == 0
    assert store.stored == set()

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.PROCESSING


@pytest.mark.asyncio
async def test_cancel_between_batches_after_first_succeeds_cleans_vectors(
    client, app, pdf_factory
) -> None:
    document_id = await _upload_two_batch_document(app, client, pdf_factory, "between.pdf")
    store = AsyncVectorStore(gate_second_batch=True)

    task = asyncio.create_task(_ingest(app, document_id, cast(VectorStore, store)))
    await asyncio.wait_for(store.second_batch_started.wait(), timeout=10)
    assert store.upsert_calls == 2
    assert store.stored, "first batch should have written something"

    task.cancel()
    # The in-flight batch must finish before cancellation reaches the handler.
    store.second_batch_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)

    assert store.delete_calls == 2  # pre-upsert replace + cancellation cleanup
    assert store.stored == set()
    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.PROCESSING


@pytest.mark.asyncio
async def test_cancel_during_shielded_upsert_cleans_after_thread_finishes(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 2.0)
    await _upload(client, pdf_factory([_PAGE_TEXT]), "shielded-upsert.pdf")
    collection = BlockingCollection()
    worker = make_worker(app, vectorstore=_real_thread_store(collection))

    task = asyncio.create_task(worker._process_next())
    await _wait_thread_event(collection.upsert_started)
    # Let the AnyIO deadline fire while the write is blocked in its thread.
    await asyncio.sleep(2.4)
    assert not task.done(), "write is shielded by abandon_on_cancel=False"

    collection.upsert_release.set()
    assert await asyncio.wait_for(task, timeout=10) is True
    await _wait_thread_event(collection.upsert_finished)

    assert len(collection.delete_times) == 2, "partial vectors were not cleaned"
    assert collection.upsert_finished_at is not None
    assert max(collection.delete_times) >= collection.upsert_finished_at, (
        "cleanup ran before the shielded upsert finished"
    )
    assert collection.stored == set()
    assert collection.upsert_finished.is_set()

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "ingestion_timeout"


@pytest.mark.asyncio
async def test_cleanup_completes_before_document_lock_release(client, app, pdf_factory) -> None:
    document_id = await _upload_two_batch_document(app, client, pdf_factory, "lock.pdf")
    store = AsyncVectorStore(gate_second_batch=True, gate_cleanup=True)

    task = asyncio.create_task(_ingest(app, document_id, cast(VectorStore, store)))
    await asyncio.wait_for(store.second_batch_started.wait(), timeout=10)
    task.cancel()
    store.second_batch_release.set()
    await asyncio.wait_for(store.cleanup_started.wait(), timeout=10)

    acquired = asyncio.Event()
    acquired_after_cleanup: list[bool] = []

    async def try_lock() -> None:
        async with app.state.document_locks.hold(document_id):
            acquired_after_cleanup.append(store.cleanup_finished.is_set())
            acquired.set()

    lock_task = asyncio.create_task(try_lock())
    await asyncio.sleep(0.1)
    assert not acquired.is_set(), "document lock was released before cleanup completed"

    store.cleanup_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)
    await asyncio.wait_for(lock_task, timeout=10)
    assert acquired.is_set()
    assert acquired_after_cleanup == [True]


@pytest.mark.asyncio
async def test_cleanup_failure_preserves_original_cancellation(client, app, pdf_factory) -> None:
    document_id = await _upload_two_batch_document(app, client, pdf_factory, "cleanup-fail.pdf")
    store = AsyncVectorStore(gate_second_batch=True, fail_cleanup=True)

    task = asyncio.create_task(_ingest(app, document_id, cast(VectorStore, store)))
    await asyncio.wait_for(store.second_batch_started.wait(), timeout=10)
    task.cancel()
    store.second_batch_release.set()

    with pytest.raises(asyncio.CancelledError) as caught:
        await asyncio.wait_for(task, timeout=10)
    assert caught.value.__cause__ is None
    assert store.delete_calls == 2
    # The failed delete leaves the partial index in place, but it must not
    # replace the CancelledError that caused the cleanup in the first place.
    assert store.stored


@pytest.mark.asyncio
async def test_deleting_tombstone_preserved_during_cancellation_cleanup(
    client, app, pdf_factory
) -> None:
    document_id = await _upload_two_batch_document(app, client, pdf_factory, "tombstone.pdf")

    async def tombstone() -> None:
        # Set the tombstone after a batch was written, so cancellation really
        # reaches the cleanup handler with vectors present.
        await _set_document_status(
            app, document_id, DocumentStatus.DELETING, error_code="vector_delete_failed"
        )

    store = AsyncVectorStore(gate_second_batch=True, after_first_batch=tombstone)

    task = asyncio.create_task(_ingest(app, document_id, cast(VectorStore, store)))
    await asyncio.wait_for(store.second_batch_started.wait(), timeout=10)
    task.cancel()
    store.second_batch_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.DELETING
    assert document.error_code == "vector_delete_failed"
    # The deletion path owns tombstone vectors; this handler must not delete them.
    assert store.delete_calls == 1


@pytest.mark.asyncio
async def test_job_reconciliation_after_external_cancellation(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 30.0)
    document_id = await _upload_two_batch_document(app, client, pdf_factory, "reconcile.pdf")
    worker = make_worker(app)
    store = AsyncVectorStore(gate_second_batch=True)
    worker.vectorstore = cast(VectorStore, store)

    task = asyncio.create_task(worker._process_next())
    await asyncio.wait_for(store.second_batch_started.wait(), timeout=10)
    task.cancel()
    store.second_batch_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)

    jobs_before = await _jobs(app)
    assert jobs_before[0].status == JobStatus.RUNNING
    document_before = await _document(app, document_id)
    assert document_before is not None
    assert document_before.status == DocumentStatus.PROCESSING

    await worker._reconcile()

    jobs_after = await _jobs(app)
    assert jobs_after[0].status == JobStatus.QUEUED
    document_after = await _document(app, document_id)
    assert document_after is not None
    assert document_after.status == DocumentStatus.QUEUED


@pytest.mark.asyncio
async def test_cancel_after_ready_commit_keeps_vectors_and_status(client, app, pdf_factory) -> None:
    document_id = await _upload_two_batch_document(app, client, pdf_factory, "ready.pdf")

    async def write_ready_then_cancel() -> None:
        async with app.state.db.session() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            document.status = DocumentStatus.READY
            document.page_count = 2
            document.chunk_count = 2
            document.indexed_at = datetime.now(UTC)
            await session.commit()
        raise asyncio.CancelledError

    store = AsyncVectorStore(cancel_on_second_batch=write_ready_then_cancel)
    with pytest.raises(asyncio.CancelledError):
        await _ingest(app, document_id, cast(VectorStore, store))

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.READY
    # READY owns its index: the cancellation handler must not delete vectors.
    assert store.delete_calls == 1
    assert store.stored


@pytest.mark.asyncio
async def test_raw_cancel_during_first_blocked_upsert_waits_for_write_and_cleanup(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 30.0)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT]), "raw-first.pdf")
    collection = BlockingCollection()
    store = _real_thread_store(collection)

    task = asyncio.create_task(_ingest(app, document_id, store))
    await _wait_thread_event(collection.upsert_started)

    acquired = asyncio.Event()
    cleanup_done_when_lock_acquired: list[bool] = []

    async def try_lock() -> None:
        async with app.state.document_locks.hold(document_id):
            cleanup_done_when_lock_acquired.append(len(collection.delete_times) >= 2)
            acquired.set()

    lock_task = asyncio.create_task(try_lock())

    task.cancel()
    await asyncio.sleep(0.05)
    # The raw cancel must not unwind the coroutine while the thread still runs.
    assert not task.done()
    assert not collection.upsert_finished.is_set()
    assert not acquired.is_set(), "document lock was released before the write finished"

    collection.upsert_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)
    await _wait_thread_event(collection.upsert_finished)
    await asyncio.wait_for(lock_task, timeout=10)

    assert collection.upsert_finished_at is not None
    assert cleanup_done_when_lock_acquired == [True]
    assert len(collection.delete_times) == 2, (
        "expected pre-upsert replace + one cancellation cleanup"
    )
    assert max(collection.delete_times) >= collection.upsert_finished_at
    assert collection.stored == set()

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.PROCESSING


@pytest.mark.asyncio
async def test_delete_route_waits_for_raw_cancelled_upsert_and_leaves_no_stale_vectors(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 30.0)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT]), "raw-delete-race.pdf")
    collection = BlockingCollection()
    store = _real_thread_store(collection)
    app.state.vectorstore = store  # deletion route uses app.state.vectorstore

    ingest_task = asyncio.create_task(_ingest(app, document_id, store))
    await _wait_thread_event(collection.upsert_started)

    delete_task = asyncio.create_task(client.delete(f"/api/v1/documents/{document_id}"))
    await asyncio.sleep(0.05)
    assert not delete_task.done(), "deletion must block on the document lock"

    ingest_task.cancel()
    await asyncio.sleep(0.05)
    assert not ingest_task.done()
    assert not delete_task.done()

    collection.upsert_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(ingest_task, timeout=10)

    response = await asyncio.wait_for(delete_task, timeout=10)
    assert response.status_code == 204, response.text
    await _wait_thread_event(collection.upsert_finished)

    assert collection.upsert_finished_at is not None
    assert len(collection.delete_times) >= 2
    assert max(collection.delete_times) >= collection.upsert_finished_at
    assert collection.stored == set(), "a stale upsert left vectors after deletion"
    assert await _document(app, document_id) is None


@pytest.mark.asyncio
async def test_repeated_raw_cancellation_is_deferred_without_busy_spin(
    client, app, pdf_factory, monkeypatch
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 30.0)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT]), "raw-repeat.pdf")
    collection = BlockingCollection()
    store = _real_thread_store(collection)

    real_sleep = asyncio.sleep
    backoff_calls = 0

    async def counted_sleep(delay, *args, **kwargs) -> None:
        nonlocal backoff_calls
        if delay == 0.001:
            backoff_calls += 1
        await real_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(ingestion_module.asyncio, "sleep", counted_sleep)

    task = asyncio.create_task(_ingest(app, document_id, store))
    await _wait_thread_event(collection.upsert_started)

    for _ in range(4):
        task.cancel()
        await real_sleep(0.01)

    assert not task.done()
    assert not collection.upsert_finished.is_set()
    assert backoff_calls >= 2, "each repeated cancellation should be explicitly deferred"
    assert backoff_calls <= 20, "the wait must not devolve into a busy-spin"

    collection.upsert_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)
    await _wait_thread_event(collection.upsert_finished)

    assert len(collection.delete_times) == 2
    assert collection.stored == set()
