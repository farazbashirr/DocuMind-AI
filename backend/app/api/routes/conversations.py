from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_session
from app.core.errors import NotFoundError
from app.core.security import require_api_key
from app.db.models import Conversation
from app.repositories.library import (
    get_conversation,
    list_conversations,
    touch_conversation,
)
from app.schemas.chat import (
    Citation,
    ConversationDetail,
    ConversationListOut,
    ConversationPatch,
    ConversationSummary,
    MessageOut,
)

router = APIRouter(
    prefix="/conversations",
    tags=["conversations"],
    dependencies=[Depends(require_api_key)],
)


def _summary(conversation: Conversation) -> ConversationSummary:
    return ConversationSummary(
        id=conversation.id,
        title=conversation.title,
        message_count=len(conversation.messages),
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


@router.get("", response_model=ConversationListOut)
async def list_conversations_route(
    session: Annotated[AsyncSession, Depends(get_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ConversationListOut:
    items, total = await list_conversations(session, limit=limit, offset=offset)
    return ConversationListOut(
        items=[_summary(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation_route(
    conversation_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> ConversationDetail:
    conversation = await get_conversation(session, conversation_id, with_messages=True)
    if conversation is None:
        raise NotFoundError("Conversation not found.", code="conversation_not_found")
    messages = [
        MessageOut(
            id=message.id,
            role=message.role,
            content=message.content,
            citations=[Citation.model_validate(item) for item in (message.citations or [])],
            created_at=message.created_at,
        )
        for message in conversation.messages
    ]
    return ConversationDetail(
        id=conversation.id,
        title=conversation.title,
        messages=messages,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


@router.patch("/{conversation_id}", response_model=ConversationSummary)
async def patch_conversation_route(
    conversation_id: str,
    payload: ConversationPatch,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> ConversationSummary:
    conversation = await get_conversation(session, conversation_id, with_messages=True)
    if conversation is None:
        raise NotFoundError("Conversation not found.", code="conversation_not_found")
    conversation.title = payload.title
    await touch_conversation(session, conversation)
    return _summary(conversation)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation_route(
    conversation_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> Response:
    conversation = await get_conversation(session, conversation_id)
    if conversation is None:
        raise NotFoundError("Conversation not found.", code="conversation_not_found")
    await session.delete(conversation)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
