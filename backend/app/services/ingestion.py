from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import cast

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
            "failed to clean vectors after deleted-document race",
            extra={"document_id": document_id},
        )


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
        )


async def _ingest_document_locked(
    *,
    document_id: str,
    db: Database,
    settings: Settings,
    embeddings: Embeddings | None,
    vectorstore: VectorStore,
    storage: LocalStorage,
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

    try:
        if embeddings is None:
            raise ConfigurationError(
                "LLM and embedding provider credentials are not configured. "
                "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment.",
                code="configuration_error",
            )

        extracted = await anyio.to_thread.run_sync(
            lambda: extract_pdf(storage.path(storage_path), max_pages=settings.max_pdf_pages)
        )
        chunks: list[TextChunk] = await anyio.to_thread.run_sync(
            lambda: chunk_pages(extracted.pages, settings)
        )
        if not chunks:
            raise IngestionError("The PDF contains no usable text chunks.")

        vectors: list[list[float]] = []
        for start in range(0, len(chunks), settings.embedding_batch_size):
            batch = chunks[start : start + settings.embedding_batch_size]
            batch_vectors = await embeddings.aembed_documents([chunk.text for chunk in batch])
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

        # Replace any previous index for this document before writing.
        await vectorstore.delete_document(document_id)
        for start in range(0, len(chunks), settings.embedding_batch_size):
            end = start + settings.embedding_batch_size
            await vectorstore.upsert(
                ids=ids[start:end],
                texts=texts[start:end],
                metadatas=metadatas[start:end],
                embeddings=vectors[start:end],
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
        await _set_status(
            db,
            document_id,
            status=DocumentStatus.FAILED,
            error_code=exc.code,
            error_message=exc.detail[:500],
        )
        raise
    except Exception as exc:
        logger.exception("ingestion failed", extra={"document_id": document_id})
        await _set_status(
            db,
            document_id,
            status=DocumentStatus.FAILED,
            error_code="ingestion_failed",
            error_message="Document processing failed. Check the server logs.",
        )
        raise IngestionError("Document processing failed.") from exc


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
