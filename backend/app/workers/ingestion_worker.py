from __future__ import annotations

import asyncio
import logging
from contextlib import suppress

import anyio
from langchain_core.embeddings import Embeddings
from sqlalchemy import select

from app.core.config import Settings
from app.core.document_locks import DocumentLocks
from app.core.errors import AppError
from app.db.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.db.session import Database
from app.integrations.vectorstore import VectorStore
from app.repositories.library import (
    get_document,
    mark_job_failed,
    mark_job_running,
    mark_job_succeeded,
    next_queued_job,
    update_document_status_if_not_deleting,
    update_document_status_if_processing,
)
from app.services.deletion import cleanup_document
from app.services.ingestion import ingest_document
from app.services.storage import LocalStorage

logger = logging.getLogger(__name__)

# Graceful shutdown needs a bounded wait that is independent of the job
# deadline. Reusing ingestion_job_timeout_seconds would conflate the two: a low
# value would trigger the job timeout path (and a FAILED transition) before a
# shutdown cancellation could be delivered. This is deliberately a
# process-level constant rather than a new Settings field.
GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 30.0


class IngestionWorker:
    """Single in-process worker backed by a durable job table.

    The database is the source of truth; on restart, interrupted jobs are reconciled.
    Swap for a Redis/Arq worker later without changing the API.
    """

    def __init__(
        self,
        *,
        db: Database,
        settings: Settings,
        embeddings: Embeddings | None,
        vectorstore: VectorStore,
        storage: LocalStorage,
        locks: DocumentLocks | None = None,
        embedding_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.embeddings = embeddings
        self.vectorstore = vectorstore
        self.storage = storage
        self.locks = locks or DocumentLocks()
        self.embedding_semaphore = embedding_semaphore
        self._event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self._stop_lock = asyncio.Lock()

    async def start(self) -> None:
        await self._reconcile()
        await self._reconcile_deletions()
        self._task = asyncio.create_task(self._run(), name="ingestion-worker")
        logger.info("ingestion worker started")

    async def stop(self) -> None:
        """Stop claiming new jobs, then drain the active job before cancelling."""
        async with self._stop_lock:
            self._stopping = True
            # Wake an idle loop. A job already running is allowed to finish.
            self._event.set()
            task = self._task
            if task is None:
                logger.info("ingestion worker stopped")
                return
            if task is asyncio.current_task():
                # The worker loop itself requested shutdown; it will exit at
                # its next loop boundary without claiming another job.
                logger.info("ingestion worker stop requested from worker task")
                return

            stop_cancelled: asyncio.CancelledError | None = None
            try:
                await asyncio.wait_for(
                    asyncio.shield(task), timeout=GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
                )
            except TimeoutError:
                logger.warning(
                    "graceful shutdown timed out; cancelling ingestion worker",
                    extra={"timeout_seconds": GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS},
                )
                task.cancel()
            except asyncio.CancelledError as exc:
                # A CancelledError from the worker task is expected and is
                # suppressed below. Only treat it as cancellation of stop()
                # itself when this caller actually has a pending cancel.
                current = asyncio.current_task()
                if current is not None and current.cancelling() > 0:
                    stop_cancelled = exc
                    task.cancel()
            finally:
                try:
                    # Cancellation of a worker job is deferred until any
                    # in-flight ChromaDB write finishes and its cleanup runs,
                    # so this await is part of the safe shutdown path.
                    with suppress(asyncio.CancelledError):
                        await asyncio.shield(task)
                finally:
                    if self._task is task:
                        self._task = None
                    logger.info("ingestion worker stopped")

            if stop_cancelled is not None:
                raise stop_cancelled

    def notify(self) -> None:
        self._event.set()

    async def _reconcile(self) -> None:
        async with self.db.session() as session:
            result = await session.execute(
                select(IngestionJob).where(IngestionJob.status == JobStatus.RUNNING)
            )
            for job in result.scalars().all():
                if job.attempts >= self.settings.ingestion_max_attempts:
                    job.status = JobStatus.FAILED
                    job.error_code = "ingestion_failed"
                    job.error_message = "Processing was interrupted too many times."
                    await update_document_status_if_not_deleting(
                        session,
                        job.document_id,
                        status=DocumentStatus.FAILED,
                        error_code=job.error_code,
                        error_message=job.error_message,
                    )
                else:
                    job.status = JobStatus.QUEUED
                    await update_document_status_if_not_deleting(
                        session,
                        job.document_id,
                        status=DocumentStatus.QUEUED,
                        clear_error=False,
                    )
            await session.commit()

    async def _reconcile_deletions(self) -> None:
        async with self.db.session() as session:
            result = await session.execute(
                select(Document.id).where(Document.status == DocumentStatus.DELETING)
            )
            document_ids = list(result.scalars().all())

        for document_id in document_ids:
            try:
                async with self.locks.hold(document_id):
                    async with self.db.session() as session:
                        document = await get_document(session, document_id)
                    if document is None:
                        continue
                    await cleanup_document(
                        document_id=document_id,
                        db=self.db,
                        storage=self.storage,
                        vectorstore=self.vectorstore,
                    )
            except Exception:
                logger.exception(
                    "deletion reconciliation failed", extra={"document_id": document_id}
                )

    async def _run(self) -> None:
        while not self._stopping:
            # stop() may have set the flag between the loop check and clear().
            self._event.clear()
            if self._stopping:
                break
            try:
                processed = await self._process_next()
            except Exception:
                logger.exception("worker job processing crashed")
                processed = False
            if self._stopping:
                break
            if not processed:
                try:
                    await self._reconcile_deletions()
                except Exception:
                    logger.exception("worker deletion reconciliation crashed")
                try:
                    await asyncio.wait_for(self._event.wait(), timeout=5)
                except TimeoutError:
                    continue

    async def _process_next(self) -> bool:
        if self._stopping:
            return False
        async with self.db.session() as session:
            job = await next_queued_job(session)
            if job is None:
                return False
            if job.attempts >= self.settings.ingestion_max_attempts:
                await mark_job_failed(session, job, "ingestion_failed", "Retry limit reached.")
                await update_document_status_if_not_deleting(
                    session,
                    job.document_id,
                    status=DocumentStatus.FAILED,
                    error_code="ingestion_failed",
                    error_message="Retry limit reached.",
                )
                await session.commit()
                return True
            await mark_job_running(session, job)
            job_id = job.id
            document_id = job.document_id

        try:
            # AnyIO cancellation (not asyncio.wait_for) is required so the
            # abandon_on_cancel=False choices inside ingest_document are honored:
            # an in-flight ChromaDB write is allowed to finish before the timeout
            # is reported, so it cannot race a retry or deletion. This is a soft
            # deadline: blocking threads are never forcibly terminated, and a
            # slow write may extend execution past the configured timeout. That
            # extension is intentional to keep write/delete consistency.
            with anyio.fail_after(self.settings.ingestion_job_timeout_seconds):
                await ingest_document(
                    document_id=document_id,
                    db=self.db,
                    settings=self.settings,
                    embeddings=self.embeddings,
                    vectorstore=self.vectorstore,
                    storage=self.storage,
                    locks=self.locks,
                    embedding_semaphore=self.embedding_semaphore,
                )
        except TimeoutError:
            # Only downgrade a document that is still PROCESSING. A deadline
            # that lands after the final READY commit must not turn a completed
            # ingestion into a failure. The conditional update and the job
            # transition share one transaction so the two cannot disagree.
            async with self.db.session() as session:
                document_failed = await update_document_status_if_processing(
                    session,
                    document_id,
                    status=DocumentStatus.FAILED,
                    error_code="ingestion_timeout",
                    error_message="Ingestion exceeded the configured time limit.",
                )
                job = await session.get(IngestionJob, job_id)
                if job is not None:
                    if document_failed:
                        await mark_job_failed(
                            session,
                            job,
                            "ingestion_timeout",
                            "Ingestion exceeded the configured time limit.",
                        )
                    else:
                        document = await session.get(Document, document_id)
                        if document is not None and document.status == DocumentStatus.READY:
                            # The document finished before the deadline was
                            # reported, so the job actually succeeded.
                            await mark_job_succeeded(session, job)
                        else:
                            await mark_job_failed(
                                session,
                                job,
                                "ingestion_timeout",
                                "Ingestion exceeded the configured time limit.",
                            )
                await session.commit()
            logger.warning(
                "ingestion job timed out",
                extra={
                    "job_id": job_id,
                    "document_id": document_id,
                    "error_code": "ingestion_timeout",
                    "timeout_seconds": self.settings.ingestion_job_timeout_seconds,
                },
            )
        except AppError as exc:
            async with self.db.session() as session:
                job = await session.get(IngestionJob, job_id)
                if job is not None:
                    await mark_job_failed(session, job, exc.code, exc.detail)
            logger.warning(
                "ingestion job failed",
                extra={"job_id": job_id, "document_id": document_id, "error_code": exc.code},
            )
        except Exception:
            async with self.db.session() as session:
                job = await session.get(IngestionJob, job_id)
                if job is not None:
                    await mark_job_failed(
                        session, job, "ingestion_failed", "Unexpected processing error."
                    )
            logger.exception(
                "ingestion job crashed",
                extra={"job_id": job_id, "document_id": document_id},
            )
        else:
            async with self.db.session() as session:
                job = await session.get(IngestionJob, job_id)
                if job is not None:
                    await mark_job_succeeded(session, job)
        return True
