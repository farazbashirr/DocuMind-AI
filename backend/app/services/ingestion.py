from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any, cast

import anyio
from langchain_core.embeddings import Embeddings
from sqlalchemy import update
from sqlalchemy.engine import CursorResult

from app.core.config import Settings
from app.core.document_locks import DocumentLocks
from app.core.errors import AppError, ConfigurationError, IngestionError
from app.db.models import Document, DocumentStatus
from app.db.session import Database
from app.integrations.vectorstore import VectorStore
from app.repositories.library import get_document, update_document_status_if_not_deleting
from app.services.chunking import TextChunk, chunk_pages
from app.services.pdf import extract_pdf
from app.services.storage import LocalStorage

logger = logging.getLogger(__name__)

_DEFAULT_LOCKS = DocumentLocks()


async def _set_status(
    db: Database,
    document_id: str,
    *,
    status: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> None:
    async with db.session() as session:
        await update_document_status_if_not_deleting(
            session,
            document_id,
            status=status,
            error_code=error_code,
            error_message=error_message,
        )
        await session.commit()


async def _drop_vectors_best_effort(vectorstore: VectorStore, document_id: str) -> None:
    try:
        await vectorstore.delete_document(document_id)
    except Exception:
        logger.exception(
            "failed to clean document vectors",
            extra={"document_id": document_id},
        )


async def _drop_vectors_after_cancel(
    db: Database,
    vectorstore: VectorStore,
    document_id: str,
) -> None:
    """Remove a partially written index while a CancelledError is being handled.

    The caller is already unwinding because of cancellation, so ordinary awaits
    cannot be trusted: an AnyIO deadline keeps re-delivering cancellation at
    every checkpoint, and a raw ``task.cancel()`` bypasses AnyIO shields
    entirely. Cleanup therefore runs in a separate task created inside an AnyIO
    shield (so the deadline cannot reach it) and the caller keeps waiting for
    that task even if more cancellations target the waiter. The ChromaDB delete
    is shielded again inside the task so ``abandon_on_cancel=False`` can finish
    the worker-thread operation instead of abandoning it.
    """

    async def cleanup() -> None:
        async with db.session() as session:
            document = await get_document(session, document_id)
        # A READY document owns its index and a DELETING tombstone is owned by
        # the deletion path; neither may have its vectors removed here.
        if document is not None and document.status in (
            DocumentStatus.READY,
            DocumentStatus.DELETING,
        ):
            return
        with anyio.CancelScope(shield=True):
            await vectorstore.delete_document(document_id)

    with anyio.CancelScope(shield=True):
        task = asyncio.create_task(cleanup(), name=f"vector-cleanup:{document_id}")
        while not task.done():
            try:
                await task
            except asyncio.CancelledError:
                # The cancellation targeted the waiter, not the separate
                # cleanup task. Keep waiting so the document lock stays held.
                continue
            except Exception:
                # A cleanup failure is recorded below; it must never replace
                # the CancelledError that this handler is preserving.
                continue
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.warning(
                    "failed to clean document vectors after cancellation",
                    exc_info=exc,
                    extra={"document_id": document_id},
                )


async def _await_in_flight_write(task: asyncio.Task[None]) -> None:
    """Wait for a ChromaDB write task even if the caller is cancelled.

    ``task`` owns a worker-thread mutation and must finish before the caller
    releases the document lock. ``asyncio.shield()`` keeps raw
    ``task.cancel()`` from reaching the child, while an AnyIO deadline is
    remembered and re-raised below so ``fail_after`` still converts it into
    ``TimeoutError``. A short AnyIO-shielded sleep avoids a hot spin during the
    wait; the stored exception is re-raised explicitly, so nothing is lost.
    """
    pending: asyncio.CancelledError | None = None
    while True:
        try:
            await asyncio.shield(task)
            break
        except asyncio.CancelledError as exc:
            if pending is None:
                pending = exc
            if task.done():
                break
            try:
                # A short shielded backoff avoids a hot spin. Raw cancellation
                # can still interrupt this sleep, so keep deferring until the
                # write task is actually done.
                with anyio.CancelScope(shield=True):
                    await asyncio.sleep(0.001)
            except asyncio.CancelledError:
                continue
    if pending is not None:
        if task.done() and not task.cancelled():
            # Consume a child failure when cancellation wins the race, so it is
            # not reported as an unretrieved task exception. The original
            # cancellation is still the exception this caller must re-raise.
            task.exception()
        raise pending


async def _ensure_active(
    db: Database,
    document_id: str,
    vectorstore: VectorStore,
) -> None:
    async with db.session() as session:
        document = await get_document(session, document_id)
    if document is None or document.status == DocumentStatus.DELETING:
        await _drop_vectors_best_effort(vectorstore, document_id)
        raise IngestionError(
            "Document was deleted during ingestion.",
            code="document_deleted",
        )


async def ingest_document(
    *,
    document_id: str,
    db: Database,
    settings: Settings,
    embeddings: Embeddings | None,
    vectorstore: VectorStore,
    storage: LocalStorage,
    locks: DocumentLocks | None = None,
    embedding_semaphore: asyncio.Semaphore | None = None,
) -> None:
    """Ingest one document's vectors and document status.

    This is the lower-level ingestion operation. It owns document status and
    vector writes, but deliberately does not own IngestionJob state; the worker
    remains solely responsible for job terminal transitions.
    """
    async with (locks or _DEFAULT_LOCKS).hold(document_id):
        await _ingest_document_locked(
            document_id=document_id,
            db=db,
            settings=settings,
            embeddings=embeddings,
            vectorstore=vectorstore,
            storage=storage,
            embedding_semaphore=embedding_semaphore,
        )


async def _ingest_document_locked(
    *,
    document_id: str,
    db: Database,
    settings: Settings,
    embeddings: Embeddings | None,
    vectorstore: VectorStore,
    storage: LocalStorage,
    embedding_semaphore: asyncio.Semaphore | None = None,
) -> None:
    async with db.session() as session:
        updated = await update_document_status_if_not_deleting(
            session,
            document_id,
            status=DocumentStatus.PROCESSING,
        )
        if not updated:
            document = await get_document(session, document_id)
            if document is None:
                raise IngestionError("Document no longer exists.", code="document_not_found")
            await _drop_vectors_best_effort(vectorstore, document_id)
            raise IngestionError(
                "Document was deleted during ingestion.",
                code="document_deleted",
            )
        document = await get_document(session, document_id)
        assert document is not None
        storage_path = document.storage_path
        filename = document.filename
        await session.commit()

    # Set once at least one ChromaDB batch has been written. If a later batch
    # or the READY transition fails, those vectors must be removed so a failed
    # document never keeps a partial index.
    vectors_written = False
    try:
        if embeddings is None:
            raise ConfigurationError(
                "LLM and embedding provider credentials are not configured. "
                "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment.",
                code="configuration_error",
            )

        # The worker's job deadline is an AnyIO cancel scope, so these choices
        # matter: extraction/chunking are read-only and may be abandoned (the
        # thread runs on but its result is discarded), while ChromaDB mutations
        # keep the default (abandon_on_cancel=False) so the deadline waits for an
        # in-flight write to finish before it is reported. That keeps a timed-out
        # job from racing a retry or deletion. Threads are never forcibly
        # terminated; the deadline is a soft bound, not a hard kill.
        extracted = await anyio.to_thread.run_sync(
            lambda: extract_pdf(storage.path(storage_path), max_pages=settings.max_pdf_pages),
            abandon_on_cancel=True,
        )
        chunks: list[TextChunk] = await anyio.to_thread.run_sync(
            lambda: chunk_pages(extracted.pages, settings),
            abandon_on_cancel=True,
        )
        if not chunks:
            raise IngestionError("The PDF contains no usable text chunks.")

        vectors: list[list[float]] = []
        for start in range(0, len(chunks), settings.embedding_batch_size):
            batch = chunks[start : start + settings.embedding_batch_size]
            if embedding_semaphore is None:
                batch_vectors = await asyncio.wait_for(
                    embeddings.aembed_documents([chunk.text for chunk in batch]),
                    timeout=settings.embedding_timeout_seconds,
                )
            else:
                async with embedding_semaphore:
                    batch_vectors = await asyncio.wait_for(
                        embeddings.aembed_documents([chunk.text for chunk in batch]),
                        timeout=settings.embedding_timeout_seconds,
                    )
            vectors.extend(batch_vectors)

        if len(vectors) != len(chunks):
            raise IngestionError("Embedding count did not match chunk count.")

        # Recheck after the slow extraction/embedding phase. Deletion and
        # ingestion share a per-document lock in this process; this also catches
        # tombstone changes made by another process before writing vectors.
        await _ensure_active(db, document_id, vectorstore)

        created_at = datetime.now(UTC).isoformat()
        ids = [f"{document_id}:{chunk.chunk_index}" for chunk in chunks]
        texts = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "document_id": document_id,
                "filename": filename,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "created_at": created_at,
                "embedding_model": settings.embedding_model,
                "embedding_provider": settings.embedding_provider,
            }
            for chunk in chunks
        ]

        async def write_batch(
            batch_ids: list[str],
            batch_texts: list[str],
            batch_metadatas: list[dict[str, Any]],
            batch_vectors: list[list[float]],
        ) -> None:
            nonlocal vectors_written
            await vectorstore.upsert(
                ids=batch_ids,
                texts=batch_texts,
                metadatas=batch_metadatas,
                embeddings=batch_vectors,
            )
            # Set the flag inside the child, immediately after the write, so
            # cancellation can never observe a completed upsert with the flag
            # still False. Only a successful upsert reaches this line.
            vectors_written = True

        # Replace any previous index for this document before writing.
        await vectorstore.delete_document(document_id)
        for start in range(0, len(chunks), settings.embedding_batch_size):
            end = start + settings.embedding_batch_size
            # The child owns the in-flight worker-thread write; the parent may
            # not leave the document lock until _await_in_flight_write says the
            # child is finished, even if raw cancellation arrives meanwhile.
            await _await_in_flight_write(
                asyncio.create_task(
                    write_batch(
                        ids[start:end],
                        texts[start:end],
                        metadatas[start:end],
                        vectors[start:end],
                    ),
                    name=f"vector-upsert:{document_id}:{start}",
                )
            )

        async with db.session() as session:
            result = await session.execute(
                update(Document)
                .where(
                    Document.id == document_id,
                    Document.status == DocumentStatus.PROCESSING,
                )
                .values(
                    page_count=extracted.page_count,
                    chunk_count=len(chunks),
                    status=DocumentStatus.READY,
                    indexed_at=datetime.now(UTC),
                    error_code=None,
                    error_message=None,
                )
            )
            if cast(CursorResult, result).rowcount != 1:
                await _drop_vectors_best_effort(vectorstore, document_id)
                vectors_written = False
                raise IngestionError(
                    "Document state changed during ingestion.",
                    code="document_deleted",
                )
            await session.commit()

        logger.info(
            "document ingested",
            extra={"document_id": document_id, "chunks": len(chunks)},
        )
    except AppError as exc:
        if vectors_written:
            await _drop_vectors_best_effort(vectorstore, document_id)
            vectors_written = False
        await _set_status(
            db,
            document_id,
            status=DocumentStatus.FAILED,
            error_code=exc.code,
            error_message=exc.detail[:500],
        )
        raise
    except TimeoutError as exc:
        if vectors_written:
            await _drop_vectors_best_effort(vectorstore, document_id)
            vectors_written = False
        logger.exception("ingestion timed out", extra={"document_id": document_id})
        await _set_status(
            db,
            document_id,
            status=DocumentStatus.FAILED,
            error_code="ingestion_timeout",
            error_message="Document processing exceeded the configured time limit.",
        )
        raise IngestionError("Document processing timed out.", code="ingestion_timeout") from exc
    except Exception as exc:
        if vectors_written:
            await _drop_vectors_best_effort(vectorstore, document_id)
            vectors_written = False
        logger.exception("ingestion failed", extra={"document_id": document_id})
        await _set_status(
            db,
            document_id,
            status=DocumentStatus.FAILED,
            error_code="ingestion_failed",
            error_message="Document processing failed. Check the server logs.",
        )
        raise IngestionError("Document processing failed.") from exc
    except asyncio.CancelledError:
        # CancelledError is a BaseException, so it bypasses the handlers above.
        # AnyIO deadline cancellation is re-raised unchanged here and converted
        # to TimeoutError by the worker; raw external cancellation also stays a
        # CancelledError. Neither job nor document state is changed: the worker
        # owns job transitions and reconciliation owns interrupted jobs. Only
        # the partial index needs removing, and it must be gone before the
        # document lock in ingest_document() is released.
        vectors_cleaned = vectors_written
        if vectors_written:
            await _drop_vectors_after_cancel(db, vectorstore, document_id)
            vectors_written = False
        logger.info(
            "ingestion cancelled",
            extra={"document_id": document_id, "vectors_cleaned": vectors_cleaned},
        )
        raise


async def mark_document_failed(db: Database, document_id: str, code: str, message: str) -> None:
    async with db.session() as session:
        await update_document_status_if_not_deleting(
            session,
            document_id,
            status=DocumentStatus.FAILED,
            error_code=code,
            error_message=message,
        )
        await session.commit()
