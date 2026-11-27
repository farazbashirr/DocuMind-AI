from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import get_chat_service
from app.core.errors import AppError
from app.core.ratelimit import enforce_chat_rate_limit
from app.core.security import require_api_key
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat import ChatService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["chat"],
    dependencies=[Depends(require_api_key), Depends(enforce_chat_rate_limit)],
)


def sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    return await service.answer(payload)


@router.post("/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> StreamingResponse:
    # Validation errors (404/409/503) are raised before the stream starts so the
    # client receives a normal problem+json response.
    prepared = await service.prepare(payload)

    async def event_generator() -> AsyncIterator[str]:
        yield ": connected\n\n"
        try:
            async for event, data in service.stream_prepared(prepared):
                if await request.is_disconnected():
                    logger.info(
                        "client disconnected during stream",
                        extra={"conversation_id": prepared.conversation_id},
                    )
                    return
                yield sse_event(event, data)
        except AppError as exc:
            yield sse_event("error", {"code": exc.code, "message": exc.detail})
        except Exception:
            logger.exception(
                "chat stream failed",
                extra={"conversation_id": prepared.conversation_id},
            )
            yield sse_event(
                "error",
                {
                    "code": "internal_error",
                    "message": "The answer stream failed. Try again.",
                },
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
