from __future__ import annotations

import asyncio
import threading
import time

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import select

from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.integrations.vectorstore import VectorStore
from app.workers.ingestion_worker import IngestionWorker

_LONG_TEXT = (
    "This document contains enough extractable text to produce at least one "
    "usable chunk for the ingestion worker timeout test."
)
_LONG_TEXT_2 = (
    "A second distinct document also contains sufficient extractable text to "
    "produce usable chunks during the worker continuation test."
)

# Long enough for extraction/chunking/embedding setup, short enough that the
# deadline fires while the gated blocking write is still in flight.
_BLOCKING_DEADLINE = 2.0
_DEADLINE_WAIT = _BLOCKING_DEADLINE + 0.4


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


async def _wait_event(event: threading.Event, limit: float = 5.0) -> None:
    deadline = time.monotonic() + limit
    while not event.is_set():
        if time.monotonic() > deadline:
            raise AssertionError("threading.Event was not set in time")
        await asyncio.sleep(0.01)


class BlockingCollection:
    """Fake Chroma collection whose upsert blocks in the worker thread.

    Mirrors the real VectorStore path: the blocking call is executed by
    ``anyio.to_thread.run_sync(..., abandon_on_cancel=False)``.
    """

    def __init__(self, *, block_upserts: bool = True) -> None:
        self.block_upserts = block_upserts
        self.upsert_started = threading.Event()
        self.upsert_release = threading.Event()
        self.upsert_finished = threading.Event()
        self.upsert_started_at: float | None = None
        self.upsert_finished_at: float | None = None
        self.delete_times: list[float] = []
        self.ops: list[tuple[str, float]] = []
        self.stored: set[str] = set()
        self._guard = threading.Lock()
        self._upsert_calls = 0

    def upsert(self, *, ids, embeddings, documents, metadatas) -> None:
        with self._guard:
            self._upsert_calls += 1
            call = self._upsert_calls
            self.upsert_started_at = time.monotonic()
            self.ops.append(("upsert_start", self.upsert_started_at))
        self.upsert_started.set()

        # Only the first upsert blocks by default; later jobs proceed normally.
        if self.block_upserts and call == 1:
            if not self.upsert_release.wait(timeout=30):
                raise RuntimeError("upsert release was never signalled")

        with self._guard:
            self.stored.update(ids)
            self.upsert_finished_at = time.monotonic()
            self.ops.append(("upsert_end", self.upsert_finished_at))
        self.upsert_finished.set()

    def delete(self, where) -> None:
        document_id = where["document_id"]
        finished = time.monotonic()
        with self._guard:
            self.stored = {item for item in self.stored if not item.startswith(f"{document_id}:")}
            self.delete_times.append(finished)
            self.ops.append(("delete", finished))


def make_fake_vectorstore(collection: BlockingCollection) -> VectorStore:
    # Bypass __init__ (which needs a real Chroma client); the methods under test
    # only use _collection.
    store = object.__new__(VectorStore)
    store._collection = collection  # type: ignore[assignment]
    return store


def make_worker(app, *, vectorstore=None, embeddings=None) -> IngestionWorker:
    return IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=embeddings if embeddings is not None else app.state.embeddings,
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


async def _jobs(app) -> list[IngestionJob]:
    async with app.state.db.session() as session:
        result = await session.execute(select(IngestionJob))
        return list(result.scalars().all())


class HangingEmbeddings(Embeddings):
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


# ---------------------------------------------------------------------------
# 1/3/4: deadline defers until the blocking upsert finishes; lock stays held
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeout_waits_for_blocking_upsert_and_lock_stays_held(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", _BLOCKING_DEADLINE)
    document_id = await _upload(
        client,
        pdf_factory([_LONG_TEXT]),
        "blocking.pdf",
    )

    collection = BlockingCollection()
    worker = make_worker(app, vectorstore=make_fake_vectorstore(collection))

    task = asyncio.create_task(worker._process_next())
    await _wait_event(collection.upsert_started)
    assert collection.upsert_started_at is not None

    # Let the configured deadline expire while the write is blocked in the thread.
    await asyncio.sleep(_DEADLINE_WAIT)
    assert not task.done(), "timeout must be deferred while the ChromaDB write runs"

    # The per-document lock must still be held by the worker during the write.
    acquired = asyncio.Event()
    acquired_at: list[float] = []

    async def try_lock() -> None:
        async with app.state.document_locks.hold(document_id):
            acquired_at.append(time.monotonic())
            acquired.set()

    lock_task = asyncio.create_task(try_lock())
    await asyncio.sleep(0.1)
    assert not acquired.is_set(), "document lock was released before the write finished"

    # Release the write. Only now may the timeout propagate and the lock free.
    collection.upsert_release.set()
    assert await task is True
    task_done_at = time.monotonic()

    await _wait_event(collection.upsert_finished)
    await asyncio.wait_for(lock_task, timeout=5)

    assert collection.upsert_finished_at is not None
    assert collection.upsert_finished_at <= task_done_at, (
        "timeout was reported before the blocking upsert finished"
    )
    assert acquired_at and acquired_at[0] >= collection.upsert_finished_at, (
        "document lock was released before the blocking upsert finished"
    )

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "ingestion_timeout"

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "failed"
    assert detail.json()["error_code"] == "ingestion_timeout"


# ---------------------------------------------------------------------------
# 5: a completed deletion cannot be followed by a stale upsert from the job
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deletion_blocks_until_upsert_finishes_and_leaves_no_vectors(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", _BLOCKING_DEADLINE)
    document_id = await _upload(
        client,
        pdf_factory([_LONG_TEXT]),
        "delete-race.pdf",
    )

    collection = BlockingCollection()
    vectorstore = make_fake_vectorstore(collection)
    app.state.vectorstore = vectorstore  # deletion route uses app.state.vectorstore
    worker = make_worker(app, vectorstore=vectorstore)

    task = asyncio.create_task(worker._process_next())
    await _wait_event(collection.upsert_started)

    delete_task = asyncio.create_task(client.delete(f"/api/v1/documents/{document_id}"))
    await asyncio.sleep(_DEADLINE_WAIT)
    assert not delete_task.done(), "deletion must block on the document lock"

    collection.upsert_release.set()
    assert await task is True

    response = await asyncio.wait_for(delete_task, timeout=10)
    assert response.status_code == 204, response.text

    assert collection.upsert_finished_at is not None
    assert collection.delete_times, "deletion must have deleted vectors"
    assert max(collection.delete_times) >= collection.upsert_finished_at, (
        "deletion completed before the in-flight upsert finished"
    )
    assert collection.stored == set(), "a stale upsert left vectors after deletion"


# ---------------------------------------------------------------------------
# 6: read-only extraction with abandon_on_cancel=True can be abandoned
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pdf_extraction_is_abandoned_at_deadline(
    client, app, pdf_factory, monkeypatch
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 0.5)
    await _upload(
        client,
        pdf_factory([_LONG_TEXT]),
        "extract.pdf",
    )

    started = threading.Event()
    finished = threading.Event()
    finished_at: list[float] = []

    def slow_extract(*args, **kwargs):
        started.set()
        # Wait for the test to release us, simulating a long extraction.
        _release.wait(timeout=10)
        finished_at.append(time.monotonic())
        finished.set()
        from app.services.pdf import ExtractedPdf

        return ExtractedPdf(
            pages=["some extractable text " * 20],
            page_count=1,
            title=None,
            text_page_count=1,
        )

    _release = threading.Event()
    monkeypatch.setattr("app.services.ingestion.extract_pdf", slow_extract)

    collection = BlockingCollection(block_upserts=False)
    worker = make_worker(app, vectorstore=make_fake_vectorstore(collection))

    started_at = time.monotonic()
    assert await worker._process_next() is True
    returned_at = time.monotonic()

    assert started.is_set(), "extraction thread never started"
    assert returned_at - started_at < 2.0, "timeout waited for the extraction thread"
    assert not finished.is_set(), "extraction thread should still be running"

    _release.set()
    await _wait_event(finished)
    assert finished_at and finished_at[0] > returned_at

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "ingestion_timeout"


# ---------------------------------------------------------------------------
# 7: worker continues with real threads after a deferred timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_continues_with_real_threads_after_timeout(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", _BLOCKING_DEADLINE)
    await _upload(
        client,
        pdf_factory([_LONG_TEXT]),
        "first.pdf",
    )
    second_id = await _upload(
        client,
        pdf_factory([_LONG_TEXT_2]),
        "second.pdf",
    )

    collection = BlockingCollection()
    worker = make_worker(app, vectorstore=make_fake_vectorstore(collection))

    first_task = asyncio.create_task(worker._process_next())
    await _wait_event(collection.upsert_started)
    await asyncio.sleep(_DEADLINE_WAIT)
    assert not first_task.done()
    collection.upsert_release.set()
    assert await first_task is True

    # Second job must be processed normally by the same worker.
    assert await worker._process_next() is True

    jobs = {job.document_id: job for job in await _jobs(app)}
    assert jobs[second_id].status == JobStatus.SUCCEEDED

    detail = await client.get(f"/api/v1/documents/{second_id}")
    assert detail.json()["status"] == "ready"


# ---------------------------------------------------------------------------
# 8: DELETING tombstone is never overwritten by a timed-out job
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deleting_tombstone_preserved_after_thread_timeout(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", _BLOCKING_DEADLINE)
    document_id = await _upload(
        client,
        pdf_factory([_LONG_TEXT]),
        "tombstone.pdf",
    )

    collection = BlockingCollection()
    worker = make_worker(app, vectorstore=make_fake_vectorstore(collection))

    task = asyncio.create_task(worker._process_next())
    await _wait_event(collection.upsert_started)

    # Simulate an out-of-band tombstone while the write is in flight.
    async with app.state.db.session() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.DELETING
        document.error_code = "vector_delete_failed"
        await session.commit()

    await asyncio.sleep(_DEADLINE_WAIT)
    collection.upsert_release.set()
    assert await task is True

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "deleting"
    assert detail.json()["error_code"] == "vector_delete_failed"


# ---------------------------------------------------------------------------
# 9: external task cancellation still propagates through the AnyIO scope
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_external_cancellation_propagates_through_fail_after(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 30.0)
    await _upload(
        client,
        pdf_factory([_LONG_TEXT]),
        "cancel.pdf",
    )

    collection = BlockingCollection()
    worker = make_worker(app, vectorstore=make_fake_vectorstore(collection))

    task = asyncio.create_task(worker._process_next())
    await _wait_event(collection.upsert_started)

    task.cancel()
    # Cancellation is deferred until the in-flight ChromaDB write finishes so
    # the document lock cannot be released ahead of the worker thread.
    assert not task.done()
    assert not collection.upsert_finished.is_set()
    collection.upsert_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)
    await _wait_event(collection.upsert_finished)


# ---------------------------------------------------------------------------
# 10: embedding semaphore is released after a job timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embedding_semaphore_released_after_job_timeout(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", _BLOCKING_DEADLINE)
    await _upload(
        client,
        pdf_factory([_LONG_TEXT]),
        "semaphore.pdf",
    )

    embeddings = HangingEmbeddings()
    worker = make_worker(app, embeddings=embeddings)

    assert await worker._process_next() is True
    assert embeddings.started.is_set()
    assert app.state.embedding_semaphore._value == (app.state.settings.embedding_max_concurrency)
