from __future__ import annotations

import logging
from datetime import UTC, datetime

import anyio
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.core.errors import AppError, ConfigurationError, IngestionError
from app.db.models import Document, DocumentStatus
from app.db.session import Database
from app.integrations.vectorstore import VectorStore
from app.repositories.library import get_document
from app.services.chunking import TextChunk, chunk_pages
from app.services.pdf import extract_pdf
from app.services.storage import LocalStorage

logger = logging.getLogger(__name__)


async def _set_status(
    db: Database,
    document_id: str,
    *,
    status: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> None:
    async with db.session() as session:
        document = await get_document(session, document_id)
        if document is None:
            return
        document.status = status
        document.error_code = error_code
        document.error_message = error_message
        await session.commit()


async def ingest_document(
    *,
    document_id: str,
    db: Database,
    settings: Settings,
    embeddings: Embeddings | None,
    vectorstore: VectorStore,
    storage: LocalStorage,
) -> None:
    async with db.session() as session:
        document = await get_document(session, document_id)
        if document is None:
            raise IngestionError("Document no longer exists.", code="document_not_found")
        document.status = DocumentStatus.PROCESSING
        document.error_code = None
        document.error_message = None
        await session.commit()
        storage_path = document.storage_path
        filename = document.filename

    if embeddings is None:
        await _set_status(
            db,
            document_id,
            status=DocumentStatus.FAILED,
            error_code="configuration_error",
            error_message="LLM and embedding provider credentials are not configured. "
            "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment.",
        )
        raise ConfigurationError(
            "LLM and embedding provider credentials are not configured. "
            "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment."
        )

    try:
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
            document = await get_document(session, document_id)
            if document is None:
                raise IngestionError("Document no longer exists.", code="document_not_found")
            document.page_count = extracted.page_count
            document.chunk_count = len(chunks)
            document.status = DocumentStatus.READY
            document.indexed_at = datetime.now(UTC)
            document.error_code = None
            document.error_message = None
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
        document: Document | None = await get_document(session, document_id)
        if document is None:
            return
        document.status = DocumentStatus.FAILED
        document.error_code = code
        document.error_message = message[:500]
        await session.commit()
