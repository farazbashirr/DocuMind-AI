from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, cast

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import select

from app.core.errors import IngestionError
from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.integrations.vectorstore import VectorStore
from app.repositories.library import update_document_status_if_processing
from app.services.ingestion import ingest_document
from app.workers import ingestion_worker as worker_module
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


def make_worker(app, *, embeddings: Embeddings | None = None) -> IngestionWorker:
    return IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=embeddings if embeddings is not None else app.state.embeddings,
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


class HangingEmbeddings(Embeddings):
    """Real ingestion reaches embeddings and blocks before any vector write."""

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
# Deterministic fake vector store for the multi-batch failure paths
# ---------------------------------------------------------------------------


class FakeVectorStore:
    """Async fake with controllable per-batch failures and cleanup behaviour."""

    def __init__(
        self,
        *,
        fail_upsert_on: int | None = None,
        fail_cleanup: bool = False,
        before_upsert_failure: Callable[[], Awaitable[None]] | None = None,
        cleanup_release: asyncio.Event | None = None,
    ) -> None:
        self.stored: set[str] = set()
        self.upsert_calls = 0
        self.delete_calls = 0
        self.fail_upsert_on = fail_upsert_on
        self.fail_cleanup = fail_cleanup
        self.before_upsert_failure = before_upsert_failure
        self.cleanup_release = cleanup_release
        self.cleanup_started = asyncio.Event()

    async def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self.upsert_calls += 1
        if self.fail_upsert_on == self.upsert_calls:
            if self.before_upsert_failure is not None:
                await self.before_upsert_failure()
            raise RuntimeError("upsert batch failed")
        self.stored.update(ids)

    async def delete_document(self, document_id: str) -> None:
        self.delete_calls += 1
        if self.delete_calls > 1:
            # The first delete is the normal pre-upsert replace; later deletes
            # are the best-effort cleanup from a failure path.
            self.cleanup_started.set()
            if self.cleanup_release is not None:
                await self.cleanup_release.wait()
            if self.fail_cleanup:
                raise RuntimeError("cleanup delete failed")
        self.stored = {item for item in self.stored if not item.startswith(f"{document_id}:")}


async def _ingest_with(app, document_id: str, store: FakeVectorStore) -> None:
    await ingest_document(
        document_id=document_id,
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=cast(VectorStore, store),
        storage=app.state.storage,
        locks=app.state.document_locks,
        embedding_semaphore=app.state.embedding_semaphore,
    )


# ---------------------------------------------------------------------------
# Part A: READY -> FAILED timeout race
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeout_while_processing_marks_document_and_job_failed(
    client, app, pdf_factory
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 2.0)
    object.__setattr__(app.state.settings, "embedding_timeout_seconds", 30.0)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT]), "processing.pdf")

    embeddings = HangingEmbeddings()
    worker = make_worker(app, embeddings=embeddings)

    assert await worker._process_next() is True
    assert embeddings.started.is_set()

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.FAILED
    assert document.error_code == "ingestion_timeout"

    jobs = await _jobs(app)
    assert len(jobs) == 1
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "ingestion_timeout"


@pytest.mark.asyncio
async def test_timeout_after_ready_commit_keeps_document_ready_and_job_succeeded(
    client, app, monkeypatch
) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 30.0)
    document_id = await _upload(client, b"%PDF-placeholder", "ready.pdf")

    async def ready_then_timeout(*args, **kwargs) -> None:
        # Simulate the deadline landing after the final READY commit.
        async with kwargs["db"].session() as session:
            document = await session.get(Document, kwargs["document_id"])
            assert document is not None
            document.status = DocumentStatus.READY
            document.page_count = 1
            document.chunk_count = 1
            document.indexed_at = datetime.now(UTC)
            document.error_code = None
            document.error_message = None
            await session.commit()
        raise TimeoutError("deadline reported after READY commit")

    monkeypatch.setattr(worker_module, "ingest_document", ready_then_timeout)

    worker = make_worker(app)
    assert await worker._process_next() is True

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.READY
    assert document.error_code is None

    jobs = await _jobs(app)
    assert len(jobs) == 1
    assert jobs[0].status == JobStatus.SUCCEEDED
    assert jobs[0].error_code is None


@pytest.mark.asyncio
async def test_timeout_while_deleting_preserves_tombstone(client, app, monkeypatch) -> None:
    object.__setattr__(app.state.settings, "ingestion_job_timeout_seconds", 0.1)
    document_id = await _upload(client, b"%PDF-placeholder", "deleting.pdf")
    await _set_document_status(
        app, document_id, DocumentStatus.DELETING, error_code="vector_delete_failed"
    )

    async def hanging_ingest(*args, **kwargs) -> None:
        await asyncio.sleep(10)

    monkeypatch.setattr(worker_module, "ingest_document", hanging_ingest)

    worker = make_worker(app)
    assert await worker._process_next() is True

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.DELETING
    assert document.error_code == "vector_delete_failed"

    jobs = await _jobs(app)
    assert jobs[0].status == JobStatus.FAILED
    assert jobs[0].error_code == "ingestion_timeout"


@pytest.mark.asyncio
async def test_conditional_processing_update_ignores_terminal_states(app) -> None:
    # Seed a document directly; no PDF or vector store is involved.
    async with app.state.db.session() as session:
        document = Document(
            id="terminal-state-doc",
            filename="terminal.pdf",
            content_type="application/pdf",
            size_bytes=1,
            sha256="a" * 64,
            storage_path="terminal.pdf",
            status=DocumentStatus.READY,
        )
        session.add(document)
        await session.commit()

    for status, code in (
        (DocumentStatus.READY, None),
        (DocumentStatus.DELETING, "vector_delete_failed"),
        (DocumentStatus.FAILED, "pdf_no_text"),
    ):
        await _set_document_status(app, "terminal-state-doc", status, error_code=code)
        async with app.state.db.session() as session:
            affected = await update_document_status_if_processing(
                session,
                "terminal-state-doc",
                status=DocumentStatus.FAILED,
                error_code="ingestion_timeout",
                error_message="must not be written",
            )
            await session.commit()

        assert affected is False
        current = await _document(app, "terminal-state-doc")
        assert current is not None
        assert current.status == status
        assert current.error_code == code


# ---------------------------------------------------------------------------
# Part B: partial vector cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_batch_upsert_failure_cleans_previous_batches(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "embedding_batch_size", 1)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT, _PAGE_TEXT_2]), "multi.pdf")
    store = FakeVectorStore(fail_upsert_on=2)

    with pytest.raises(IngestionError) as caught:
        await _ingest_with(app, document_id, store)

    assert caught.value.code == "ingestion_failed"
    assert store.upsert_calls == 2
    assert store.delete_calls == 2  # initial replace + cleanup
    assert store.stored == set()

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.FAILED
    assert document.error_code == "ingestion_failed"


@pytest.mark.asyncio
async def test_failed_first_batch_does_not_run_cleanup(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "embedding_batch_size", 1)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT, _PAGE_TEXT_2]), "first-fail.pdf")
    store = FakeVectorStore(fail_upsert_on=1)

    with pytest.raises(IngestionError) as caught:
        await _ingest_with(app, document_id, store)

    assert caught.value.code == "ingestion_failed"
    assert store.upsert_calls == 1
    assert store.delete_calls == 1  # only the pre-upsert replace, no cleanup
    assert store.stored == set()


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_replace_upsert_exception(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "embedding_batch_size", 1)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT, _PAGE_TEXT_2]), "cleanup-fail.pdf")
    store = FakeVectorStore(fail_upsert_on=2, fail_cleanup=True)

    with pytest.raises(IngestionError) as caught:
        await _ingest_with(app, document_id, store)

    assert caught.value.code == "ingestion_failed"
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == "upsert batch failed"
    assert store.delete_calls == 2


@pytest.mark.asyncio
async def test_deleting_tombstone_preserved_during_cleanup(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "embedding_batch_size", 1)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT, _PAGE_TEXT_2]), "tombstone.pdf")

    async def set_deleting() -> None:
        await _set_document_status(
            app, document_id, DocumentStatus.DELETING, error_code="vector_delete_failed"
        )

    store = FakeVectorStore(fail_upsert_on=2, before_upsert_failure=set_deleting)
    with pytest.raises(IngestionError):
        await _ingest_with(app, document_id, store)

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.DELETING
    assert document.error_code == "vector_delete_failed"
    assert store.delete_calls == 2
    assert store.stored == set()


@pytest.mark.asyncio
async def test_document_lock_held_until_cleanup_completes(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "embedding_batch_size", 1)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT, _PAGE_TEXT_2]), "lock.pdf")
    cleanup_release = asyncio.Event()
    store = FakeVectorStore(fail_upsert_on=2, cleanup_release=cleanup_release)

    task = asyncio.create_task(_ingest_with(app, document_id, store))
    await asyncio.wait_for(store.cleanup_started.wait(), timeout=10)
    assert store.delete_calls == 2

    acquired = asyncio.Event()

    async def try_lock() -> None:
        async with app.state.document_locks.hold(document_id):
            acquired.set()

    lock_task = asyncio.create_task(try_lock())
    await asyncio.sleep(0.1)
    assert not acquired.is_set(), "document lock was released before cleanup completed"

    cleanup_release.set()
    with pytest.raises(IngestionError):
        await asyncio.wait_for(task, timeout=10)
    await asyncio.wait_for(lock_task, timeout=10)
    assert acquired.is_set()
    assert store.stored == set()


@pytest.mark.asyncio
async def test_successful_multi_batch_ingestion_is_unaffected(client, app, pdf_factory) -> None:
    object.__setattr__(app.state.settings, "embedding_batch_size", 1)
    document_id = await _upload(client, pdf_factory([_PAGE_TEXT, _PAGE_TEXT_2]), "success.pdf")
    store = FakeVectorStore()

    await _ingest_with(app, document_id, store)

    document = await _document(app, document_id)
    assert document is not None
    assert document.status == DocumentStatus.READY
    assert document.chunk_count is not None and document.chunk_count >= 2
    assert store.upsert_calls == document.chunk_count
    assert store.delete_calls == 1  # no cleanup was needed
    assert len(store.stored) == document.chunk_count
