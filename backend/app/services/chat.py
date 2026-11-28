from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.core.config import Settings
from app.core.errors import (
    ConfigurationError,
    ConflictError,
    LLMError,
    NotFoundError,
)
from app.db.models import (
    Conversation,
    DocumentStatus,
    Message,
    MessageRole,
)
from app.db.session import Database
from app.integrations.vectorstore import VectorStore
from app.repositories.library import (
    get_conversation,
    get_documents_by_ids,
    list_recent_messages,
    ready_document_ids,
)
from app.schemas.chat import ChatRequest, ChatResponse, Citation, Usage
from app.services.prompts import REFUSAL, build_messages
from app.services.retrieval import RetrievedChunk, build_context, retrieve

logger = logging.getLogger(__name__)

StreamEvent = tuple[str, dict[str, Any]]


@dataclass
class PreparedChat:
    conversation_id: str
    assistant_message_id: str
    question: str
    document_ids: list[str]
    history: list[Message]
    top_k: int


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def _usage(response: Any) -> Usage:
    metadata = getattr(response, "usage_metadata", None) or {}
    return Usage(
        prompt_tokens=metadata.get("input_tokens"),
        completion_tokens=metadata.get("output_tokens"),
    )


def to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(
            index=index,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            score=round(chunk.score, 4),
            snippet=chunk.text[:300],
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


class ChatService:
    def __init__(
        self,
        *,
        db: Database,
        settings: Settings,
        embeddings: Embeddings | None,
        llm: BaseChatModel | None,
        vectorstore: VectorStore,
        embedding_semaphore: asyncio.Semaphore | None = None,
        llm_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.embeddings = embeddings
        self.llm = llm
        self.vectorstore = vectorstore
        self.embedding_semaphore = embedding_semaphore
        self.llm_semaphore = llm_semaphore or asyncio.Semaphore(
            max(1, settings.llm_max_concurrency)
        )
        self._semaphore = self.llm_semaphore

    @property
    def can_answer(self) -> bool:
        return self.embeddings is not None and self.llm is not None

    async def prepare(self, payload: ChatRequest) -> PreparedChat:
        if not self.can_answer:
            raise ConfigurationError(
                "LLM and embedding provider credentials are not configured. "
                "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment."
            )

        async with self.db.session() as session:
            if payload.conversation_id:
                conversation = await get_conversation(session, payload.conversation_id)
                if conversation is None:
                    raise NotFoundError("Conversation not found.", code="conversation_not_found")
                history = await list_recent_messages(
                    session,
                    conversation.id,
                    limit=self.settings.max_history_messages,
                )
            else:
                conversation = Conversation(id=str(uuid.uuid4()), title=payload.question[:80])
                session.add(conversation)
                history = []

            if payload.document_ids is not None:
                requested = list(dict.fromkeys(payload.document_ids))
                documents = await get_documents_by_ids(session, requested)
                found = {document.id for document in documents}
                missing = [doc_id for doc_id in requested if doc_id not in found]
                if missing:
                    raise NotFoundError(
                        "One or more documents were not found.",
                        code="document_not_found",
                        extra={"document_ids": missing},
                    )
                not_ready = [
                    document.id for document in documents if document.status != DocumentStatus.READY
                ]
                if not_ready:
                    raise ConflictError(
                        "One or more documents are still processing.",
                        code="document_not_ready",
                        extra={"document_ids": not_ready},
                    )
                document_ids = requested
            else:
                document_ids = await ready_document_ids(session)

            session.add(
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id=conversation.id,
                    role=MessageRole.USER,
                    content=payload.question,
                )
            )
            conversation.updated_at = datetime.now(UTC)
            await session.commit()
            conversation_id = conversation.id

        return PreparedChat(
            conversation_id=conversation_id,
            assistant_message_id=str(uuid.uuid4()),
            question=payload.question,
            document_ids=document_ids,
            history=history,
            top_k=payload.top_k,
        )

    async def _retrieve(self, prepared: PreparedChat) -> list[RetrievedChunk]:
        return await retrieve(
            question=prepared.question,
            document_ids=prepared.document_ids,
            top_k=prepared.top_k,
            settings=self.settings,
            embeddings=self.embeddings,
            vectorstore=self.vectorstore,
            embedding_semaphore=self.embedding_semaphore,
        )

    async def _invoke(self, messages: list[BaseMessage]) -> Any:
        if self.llm is None:
            raise ConfigurationError(
                "LLM and embedding provider credentials are not configured. "
                "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment."
            )
        try:
            async with self._semaphore:
                return await asyncio.wait_for(
                    self.llm.ainvoke(messages),
                    timeout=self.settings.llm_timeout_seconds,
                )
        except Exception as exc:
            logger.exception("llm invocation failed")
            raise LLMError("The language model request failed. Try again.") from exc

    async def answer(self, payload: ChatRequest) -> ChatResponse:
        prepared = await self.prepare(payload)
        started = time.perf_counter()
        chunks = await self._retrieve(prepared)
        context, selected = build_context(chunks, max_tokens=self.settings.max_context_tokens)
        if not selected:
            text = REFUSAL
            citations: list[Citation] = []
            usage = Usage()
        else:
            messages = build_messages(
                question=prepared.question, context=context, history=prepared.history
            )
            response = await self._invoke(messages)
            text = content_to_text(getattr(response, "content", "")).strip() or REFUSAL
            citations = to_citations(selected)
            usage = _usage(response)

        latency_ms = int((time.perf_counter() - started) * 1000)
        await self._persist(
            prepared,
            text=text,
            citations=citations,
            usage=usage,
            latency_ms=latency_ms,
        )
        return ChatResponse(
            conversation_id=prepared.conversation_id,
            message_id=prepared.assistant_message_id,
            answer=text,
            citations=citations,
            usage=usage,
            latency_ms=latency_ms,
            model=self.settings.chat_model,
        )

    async def stream_prepared(self, prepared: PreparedChat) -> AsyncIterator[StreamEvent]:
        yield (
            "meta",
            {
                "conversation_id": prepared.conversation_id,
                "message_id": prepared.assistant_message_id,
            },
        )
        started = time.perf_counter()
        chunks = await self._retrieve(prepared)
        context, selected = build_context(chunks, max_tokens=self.settings.max_context_tokens)
        citations = to_citations(selected)
        yield ("sources", {"citations": [citation.model_dump() for citation in citations]})

        if not selected:
            latency_ms = int((time.perf_counter() - started) * 1000)
            yield ("token", {"delta": REFUSAL})
            await self._persist(
                prepared,
                text=REFUSAL,
                citations=[],
                usage=Usage(),
                latency_ms=latency_ms,
            )
            yield (
                "done",
                {
                    "usage": Usage().model_dump(),
                    "latency_ms": latency_ms,
                    "model": self.settings.chat_model,
                },
            )
            return

        messages = build_messages(
            question=prepared.question, context=context, history=prepared.history
        )
        buffer: list[str] = []
        usage = Usage()
        if self.llm is None:
            raise ConfigurationError(
                "LLM and embedding provider credentials are not configured. "
                "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment."
            )

        try:
            async with asyncio.timeout(self.settings.llm_streaming_timeout_seconds):
                async with self._semaphore:
                    async for chunk in self.llm.astream(messages):
                        delta = content_to_text(getattr(chunk, "content", ""))
                        if delta:
                            buffer.append(delta)
                            yield ("token", {"delta": delta})
                        chunk_usage = getattr(chunk, "usage_metadata", None)
                        if chunk_usage:
                            usage = Usage(
                                prompt_tokens=chunk_usage.get("input_tokens"),
                                completion_tokens=chunk_usage.get("output_tokens"),
                            )
        except TimeoutError as exc:
            partial = "".join(buffer)
            if partial:
                await self._persist(
                    prepared,
                    text=partial,
                    citations=citations,
                    usage=usage,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
            logger.exception("llm streaming timed out")
            raise LLMError("The language model stream timed out. Try again.") from exc
        except Exception as exc:
            partial = "".join(buffer)
            if partial:
                await self._persist(
                    prepared,
                    text=partial,
                    citations=citations,
                    usage=usage,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
            logger.exception("llm streaming failed")
            raise LLMError("The language model stream failed. Try again.") from exc

        text = "".join(buffer).strip()
        if not text:
            text = REFUSAL
            yield ("token", {"delta": REFUSAL})
        latency_ms = int((time.perf_counter() - started) * 1000)
        await self._persist(
            prepared,
            text=text,
            citations=citations,
            usage=usage,
            latency_ms=latency_ms,
        )
        yield (
            "done",
            {
                "usage": usage.model_dump(),
                "latency_ms": latency_ms,
                "model": self.settings.chat_model,
            },
        )

    async def _persist(
        self,
        prepared: PreparedChat,
        *,
        text: str,
        citations: list[Citation],
        usage: Usage,
        latency_ms: int,
    ) -> None:
        try:
            async with self.db.session() as session:
                session.add(
                    Message(
                        id=prepared.assistant_message_id,
                        conversation_id=prepared.conversation_id,
                        role=MessageRole.ASSISTANT,
                        content=text,
                        citations=[citation.model_dump() for citation in citations],
                        model=self.settings.chat_model,
                        prompt_tokens=usage.prompt_tokens,
                        completion_tokens=usage.completion_tokens,
                        latency_ms=latency_ms,
                    )
                )
                conversation = await get_conversation(session, prepared.conversation_id)
                if conversation is not None:
                    conversation.updated_at = datetime.now(UTC)
                await session.commit()
        except Exception:
            logger.exception(
                "failed to persist assistant message",
                extra={"conversation_id": prepared.conversation_id},
            )
