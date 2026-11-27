from __future__ import annotations

from dataclasses import dataclass

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings

ENCODING_NAME = "cl100k_base"


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int
    chunk_index: int
    token_count: int


def chunk_pages(pages: list[str], settings: Settings) -> list[TextChunk]:
    """Page-aware token chunking. Page numbers stay exact for citations."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING_NAME,
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    encoding = tiktoken.get_encoding(ENCODING_NAME)

    chunks: list[TextChunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue
        for piece in splitter.split_text(page_text):
            text = piece.strip()
            if not text:
                continue
            token_count = len(encoding.encode(text))
            if token_count < settings.min_chunk_tokens:
                continue
            chunks.append(
                TextChunk(
                    text=text,
                    page=page_number,
                    chunk_index=len(chunks),
                    token_count=token_count,
                )
            )
            if len(chunks) >= settings.max_chunks_per_document:
                return chunks
    return chunks
