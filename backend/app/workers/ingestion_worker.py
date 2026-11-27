from __future__ import annotations

import asyncio
import logging
from contextlib import suppress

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
)
from app.services.deletion import cleanup_document
from app.services.ingestion import ingest_document
from app.services.storage import LocalStorage

logger = logging.getLogger(__name__)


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
    ) -> None:
        self.db = db
        self.settings = settings
        self.embeddings = embeddings
        self.vectorstore = vectorstore
        self.storage = storage
        self.locks = locks or DocumentLocks()
        self._event = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._stopping = False

    async def start(self) -> None:
        await self._reconcile()
        await self._reconcile_deletions()
        self._task = asyncio.create_task(self._run(), name="ingestion-worker")
        logger.info("ingestion worker started")

    async def stop(self) -> None:
        self._stopping = True
        self._event.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        logger.info("ingestion worker stopped")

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
            self._event.clear()
            try:
                processed = await self._process_next()
            except Exception:
                logger.exception("worker job processing crashed")
                processed = False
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
            await ingest_document(
                document_id=document_id,
                db=self.db,
                settings=self.settings,
                embeddings=self.embeddings,
                vectorstore=self.vectorstore,
                storage=self.storage,
                locks=self.locks,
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
