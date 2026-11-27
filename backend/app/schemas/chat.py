from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    index: int
    document_id: str
    filename: str
    page: int
    chunk_index: int
    score: float
    snippet: str


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] | None = None
    conversation_id: str | None = None
    top_k: int = Field(default=8, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    citations: list[Citation]
    usage: Usage
    latency_ms: int
    model: str | None


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    citations: list[Citation] | None
    created_at: datetime


class ConversationSummary(BaseModel):
    id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationListOut(BaseModel):
    items: list[ConversationSummary]
    total: int
    limit: int
    offset: int


class ConversationDetail(BaseModel):
    id: str
    title: str
    messages: list[MessageOut]
    created_at: datetime
    updated_at: datetime


class ConversationPatch(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        return value.strip() or "Untitled conversation"
