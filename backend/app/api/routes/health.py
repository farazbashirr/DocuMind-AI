from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_session, get_vectorstore
from app.core.config import Settings
from app.core.errors import ServiceUnavailableError
from app.db.models import Document, DocumentStatus
from app.integrations.vectorstore import VectorStore
from app.schemas.common import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(settings: Annotated[Settings, Depends(get_app_settings)]) -> HealthResponse:
    return HealthResponse(
        status="ok", version=settings.app_version, environment=settings.environment
    )


@router.get("/ready", response_model=ReadyResponse)
async def ready(
    settings: Annotated[Settings, Depends(get_app_settings)],
    session: Annotated[AsyncSession, Depends(get_session)],
    vectorstore: Annotated[VectorStore, Depends(get_vectorstore)],
) -> ReadyResponse:
    try:
        await session.execute(select(1))
        vector_count = await vectorstore.count()
    except Exception as exc:
        raise ServiceUnavailableError("The database or vector store is not reachable.") from exc

    if not settings.provider_configured:
        raise ServiceUnavailableError(
            "LLM and embedding provider credentials are not configured.",
            extra={
                "openai_configured": settings.openai_configured,
                "provider_configured": False,
            },
        )

    ready_count = int(
        (
            await session.execute(
                select(func.count())
                .select_from(Document)
                .where(Document.status == DocumentStatus.READY)
            )
        ).scalar_one()
    )
    return ReadyResponse(
        status="ready",
        database="ok",
        vector_store="ok",
        openai_configured=settings.provider_configured,
        documents_ready=ready_count,
        vectors_indexed=vector_count,
    )
