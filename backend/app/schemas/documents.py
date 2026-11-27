from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    size_bytes: int
    page_count: int | None
    chunk_count: int | None
    status: str
    error_code: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int
