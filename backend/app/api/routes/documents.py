from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    get_app_settings,
    get_db,
    get_document_locks,
    get_session,
    get_storage,
    get_vectorstore,
    get_worker,
)
from app.core.config import Settings
from app.core.document_locks import DocumentLocks
from app.core.errors import ConflictError, NotFoundError, UnsupportedMediaTypeError
from app.core.ratelimit import enforce_upload_rate_limit
from app.core.security import (
    looks_like_pdf,
    require_api_key,
    sanitize_filename,
    validate_document_id,
)
from app.db.models import Document, DocumentStatus
from app.db.session import Database
from app.integrations.vectorstore import VectorStore
from app.repositories.library import (
    get_document,
    get_document_by_hash,
    list_documents,
    new_job,
    queue_failed_document,
)
from app.schemas.documents import DocumentListOut, DocumentOut
from app.services.deletion import cleanup_document
from app.services.storage import LocalStorage
from app.workers.ingestion_worker import IngestionWorker

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
)


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=DocumentOut)
async def upload_document(
    file: Annotated[UploadFile, File()],
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    storage: Annotated[LocalStorage, Depends(get_storage)],
    worker: Annotated[IngestionWorker | None, Depends(get_worker)],
    _: Annotated[None, Depends(enforce_upload_rate_limit)] = None,
) -> Document:
    if not file.filename:
        raise UnsupportedMediaTypeError("A PDF file is required.")

    filename = sanitize_filename(file.filename)
    if not file.filename.lower().endswith(".pdf") or not filename.lower().endswith(".pdf"):
        raise UnsupportedMediaTypeError("Only PDF files are supported.")

    stored_name = f"{uuid.uuid4()}.pdf"
    try:
        size, sha256 = await storage.save_upload(
            file, stored_name, max_bytes=settings.max_upload_bytes
        )
    except ValueError as e:
        await file.close()
        raise UnsupportedMediaTypeError(str(e)) from e
    finally:
        await file.close()

    path = storage.path(stored_name)
    with path.open("rb") as handle:
        if not looks_like_pdf(handle.read(5)):
            storage.delete(stored_name)
            raise UnsupportedMediaTypeError("The uploaded file is not a valid PDF.")

    existing = await get_document_by_hash(session, sha256)
    if existing is not None:
        storage.delete(stored_name)
        raise ConflictError(
            "This PDF has already been uploaded.",
            code="duplicate_document",
            extra={"existing_document_id": existing.id},
        )

    document = Document(
        id=str(uuid.uuid4()),
        filename=filename,
        size_bytes=size,
        sha256=sha256,
        storage_path=stored_name,
        status=DocumentStatus.QUEUED,
    )
    session.add(document)
    session.add(new_job(document.id))
    try:
        await session.commit()
    except IntegrityError as exc:
        # The unique sha256 constraint is the final arbiter for concurrent uploads.
        await session.rollback()
        existing = await get_document_by_hash(session, sha256)
        storage.delete(stored_name)
        extra = {"existing_document_id": existing.id} if existing is not None else {}
        raise ConflictError(
            "This PDF has already been uploaded.",
            code="duplicate_document",
            extra=extra,
        ) from exc
    await session.refresh(document)

    if worker is not None:
        worker.notify()
    return document


@router.get("", response_model=DocumentListOut)
async def list_documents_route(
    session: Annotated[AsyncSession, Depends(get_session)],
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListOut:
    items, total = await list_documents(
        session,
        status=status_filter.value if status_filter else None,
        query=q,
        limit=limit,
        offset=offset,
    )
    return DocumentListOut(
        items=[DocumentOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document_route(
    document_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> Document:
    validate_document_id(document_id)
    document = await get_document(session, document_id)
    if document is None:
        raise NotFoundError("Document not found.", code="document_not_found")
    return document


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_202_ACCEPTED: {
            "description": (
                "Deletion accepted but cleanup is incomplete. The document remains in "
                "`deleting` state; retry after the interval in `Retry-After`."
            ),
            "headers": {
                "Retry-After": {
                    "description": "Seconds to wait before retrying deletion.",
                    "schema": {"type": "integer", "example": 5},
                }
            },
        }
    },
)
async def delete_document_route(
    document_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    db: Annotated[Database, Depends(get_db)],
    storage: Annotated[LocalStorage, Depends(get_storage)],
    vectorstore: Annotated[VectorStore, Depends(get_vectorstore)],
    locks: Annotated[DocumentLocks, Depends(get_document_locks)],
) -> Response:
    """Delete a document after vector, file, and database cleanup succeeds.

    A `202` means deletion was accepted but cleanup is incomplete; the document
    remains tombstoned as `deleting` and `Retry-After` gives the retry interval.
    """
    validate_document_id(document_id)
    async with locks.hold(document_id):
        document = await get_document(session, document_id)
        if document is None:
            raise NotFoundError("Document not found.", code="document_not_found")

        if document.status != DocumentStatus.DELETING:
            document.status = DocumentStatus.DELETING
            document.error_code = None
            document.error_message = None
            await session.commit()

        completed = await cleanup_document(
            document_id=document_id,
            db=db,
            storage=storage,
            vectorstore=vectorstore,
        )

    if completed:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return Response(
        status_code=status.HTTP_202_ACCEPTED,
        headers={"Retry-After": "5"},
    )


@router.post(
    "/{document_id}/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentOut,
)
async def retry_document_route(
    document_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    worker: Annotated[IngestionWorker | None, Depends(get_worker)],
) -> Document:
    validate_document_id(document_id)
    document = await get_document(session, document_id)
    if document is None:
        raise NotFoundError("Document not found.", code="document_not_found")
    if not await queue_failed_document(session, document_id):
        raise ConflictError("Only failed documents can be retried.", code="document_not_failed")

    document = await get_document(session, document_id)
    assert document is not None
    session.add(new_job(document.id))
    await session.commit()
    await session.refresh(document)

    if worker is not None:
        worker.notify()
    return document


@router.get("/{document_id}/file")
async def get_document_file(
    document_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    storage: Annotated[LocalStorage, Depends(get_storage)],
) -> FileResponse:
    validate_document_id(document_id)
    document = await get_document(session, document_id)
    if document is None:
        raise NotFoundError("Document not found.", code="document_not_found")
    path = storage.path(document.storage_path)
    if not path.exists():
        raise NotFoundError("Stored file not found.", code="file_not_found")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=document.filename,
        content_disposition_type="inline",
    )
