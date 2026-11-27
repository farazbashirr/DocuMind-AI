from __future__ import annotations

import logging

from app.db.models import DocumentStatus
from app.db.session import Database
from app.integrations.vectorstore import VectorStore
from app.repositories.library import get_document
from app.services.storage import LocalStorage

logger = logging.getLogger(__name__)

VECTOR_DELETE_FAILED = "vector_delete_failed"
STORAGE_DELETE_FAILED = "storage_delete_failed"
DELETE_COMMIT_FAILED = "delete_commit_failed"


async def _mark_failure(
    db: Database,
    document_id: str,
    *,
    error_code: str,
    error_message: str,
) -> None:
    async with db.session() as session:
        document = await get_document(session, document_id)
        if document is None:
            return
        document.status = DocumentStatus.DELETING
        document.error_code = error_code
        document.error_message = error_message[:500]
        await session.commit()


async def cleanup_document(
    *,
    document_id: str,
    db: Database,
    storage: LocalStorage,
    vectorstore: VectorStore,
) -> bool:
    """Run one idempotent cleanup attempt; return True only when fully deleted.

    The caller must hold the document lock. Failure states remain durable as a
    `deleting` tombstone so repeated DELETE calls or reconciliation can retry.
    """
    async with db.session() as session:
        document = await get_document(session, document_id)
        storage_path = document.storage_path if document is not None else None

    try:
        await vectorstore.delete_document(document_id)
    except Exception as exc:
        logger.warning(
            "deletion cleanup failed at vector store",
            extra={"document_id": document_id},
            exc_info=exc,
        )
        await _mark_failure(
            db,
            document_id,
            error_code=VECTOR_DELETE_FAILED,
            error_message="The document index could not be deleted.",
        )
        return False

    if storage_path is not None:
        try:
            storage.delete(storage_path)
        except Exception as exc:
            logger.warning(
                "deletion cleanup failed at storage",
                extra={"document_id": document_id},
                exc_info=exc,
            )
            await _mark_failure(
                db,
                document_id,
                error_code=STORAGE_DELETE_FAILED,
                error_message="The stored PDF could not be deleted.",
            )
            return False

    async with db.session() as session:
        document = await get_document(session, document_id)
        if document is not None:
            try:
                await session.delete(document)
                await session.commit()
            except Exception as exc:
                await session.rollback()
                logger.warning(
                    "deletion cleanup failed at database commit",
                    extra={"document_id": document_id},
                    exc_info=exc,
                )
                await _mark_failure(
                    db,
                    document_id,
                    error_code=DELETE_COMMIT_FAILED,
                    error_message="The document record could not be deleted.",
                )
                return False

    logger.info("document deletion completed", extra={"document_id": document_id})
    return True
