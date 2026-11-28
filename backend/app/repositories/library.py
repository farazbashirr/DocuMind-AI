from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import cast

from sqlalchemy import func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import (
    Conversation,
    Document,
    DocumentStatus,
    IngestionJob,
    JobStage,
    JobStatus,
    Message,
)


async def get_document(session: AsyncSession, document_id: str) -> Document | None:
    return await session.get(Document, document_id)


async def get_document_by_hash(session: AsyncSession, sha256: str) -> Document | None:
    result = await session.execute(select(Document).where(Document.sha256 == sha256))
    return result.scalar_one_or_none()


async def list_documents(
    session: AsyncSession,
    *,
    status: str | None = None,
    query: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[Document], int]:
    conditions = []
    if status:
        conditions.append(Document.status == status)
    if query:
        conditions.append(Document.filename.ilike(f"%{query}%"))

    count_stmt = select(func.count()).select_from(Document)
    list_stmt = select(Document)
    if conditions:
        count_stmt = count_stmt.where(*conditions)
        list_stmt = list_stmt.where(*conditions)

    total = int((await session.execute(count_stmt)).scalar_one())
    result = await session.execute(
        list_stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset)
    )
    return list(result.scalars().all()), total


async def ready_document_ids(session: AsyncSession) -> list[str]:
    result = await session.execute(
        select(Document.id).where(Document.status == DocumentStatus.READY)
    )
    return list(result.scalars().all())


async def get_documents_by_ids(session: AsyncSession, ids: list[str]) -> list[Document]:
    if not ids:
        return []
    result = await session.execute(select(Document).where(Document.id.in_(ids)))
    return list(result.scalars().all())


async def queue_failed_document(session: AsyncSession, document_id: str) -> bool:
    """Atomically move a failed document back to queued.

    Returns True only for the request that won the conditional update.
    """
    result = await session.execute(
        update(Document)
        .where(Document.id == document_id, Document.status == DocumentStatus.FAILED)
        .values(
            status=DocumentStatus.QUEUED,
            error_code=None,
            error_message=None,
        )
    )
    return cast(CursorResult, result).rowcount == 1


async def update_document_status_if_not_deleting(
    session: AsyncSession,
    document_id: str,
    *,
    status: str,
    error_code: str | None = None,
    error_message: str | None = None,
    clear_error: bool = True,
) -> bool:
    """Conditionally update document status, never reviving a delete tombstone."""
    values: dict[str, str | None] = {"status": status}
    if clear_error:
        values["error_code"] = error_code
        values["error_message"] = error_message[:500] if error_message is not None else None
    result = await session.execute(
        update(Document)
        .where(
            Document.id == document_id,
            Document.status != DocumentStatus.DELETING,
        )
        .values(**values)
    )
    return cast(CursorResult, result).rowcount == 1


async def update_document_status_if_processing(
    session: AsyncSession,
    document_id: str,
    *,
    status: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> bool:
    """Conditionally update a document only while it is still PROCESSING.

    Timeout handling uses this so a document that already reached a terminal
    state (READY, FAILED, DELETING) is never downgraded. Returns True only when
    exactly one PROCESSING row was updated.
    """
    result = await session.execute(
        update(Document)
        .where(
            Document.id == document_id,
            Document.status == DocumentStatus.PROCESSING,
        )
        .values(
            status=status,
            error_code=error_code,
            error_message=error_message[:500] if error_message is not None else None,
        )
    )
    return cast(CursorResult, result).rowcount == 1


def new_job(document_id: str) -> IngestionJob:
    return IngestionJob(
        id=str(uuid.uuid4()),
        document_id=document_id,
        status=JobStatus.QUEUED,
        stage=JobStage.EXTRACT,
    )


async def next_queued_job(session: AsyncSession) -> IngestionJob | None:
    result = await session.execute(
        select(IngestionJob)
        .where(IngestionJob.status == JobStatus.QUEUED)
        .order_by(IngestionJob.created_at)
        .limit(1)
    )
    return result.scalar_one_or_none()


async def mark_job_running(session: AsyncSession, job: IngestionJob) -> None:
    job.status = JobStatus.RUNNING
    job.stage = JobStage.EXTRACT
    job.started_at = datetime.now(UTC)
    job.attempts += 1
    await session.commit()


async def mark_job_succeeded(session: AsyncSession, job: IngestionJob) -> None:
    job.status = JobStatus.SUCCEEDED
    job.stage = JobStage.DONE
    job.finished_at = datetime.now(UTC)
    job.error_code = None
    job.error_message = None
    await session.commit()


async def mark_job_failed(
    session: AsyncSession, job: IngestionJob, code: str, message: str
) -> None:
    job.status = JobStatus.FAILED
    job.finished_at = datetime.now(UTC)
    job.error_code = code
    job.error_message = message[:500]
    await session.commit()


async def list_conversations(
    session: AsyncSession, *, limit: int = 50, offset: int = 0
) -> tuple[list[Conversation], int]:
    total = int(
        (await session.execute(select(func.count()).select_from(Conversation))).scalar_one()
    )
    result = await session.execute(
        select(Conversation)
        .options(selectinload(Conversation.messages))
        .order_by(Conversation.updated_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all()), total


async def get_conversation(
    session: AsyncSession, conversation_id: str, *, with_messages: bool = False
) -> Conversation | None:
    if with_messages:
        result = await session.execute(
            select(Conversation)
            .options(selectinload(Conversation.messages))
            .where(Conversation.id == conversation_id)
        )
        return result.scalar_one_or_none()
    return await session.get(Conversation, conversation_id)


async def list_recent_messages(
    session: AsyncSession, conversation_id: str, *, limit: int
) -> list[Message]:
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
    )
    messages = list(result.scalars().all())
    messages.reverse()
    return messages


async def touch_conversation(session: AsyncSession, conversation: Conversation) -> None:
    conversation.updated_at = datetime.now(UTC)
    await session.commit()
