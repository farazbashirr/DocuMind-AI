from __future__ import annotations

import asyncio
from dataclasses import dataclass

import tiktoken
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.core.errors import ConfigurationError, LLMError
from app.integrations.vectorstore import VectorStore

ENCODING_NAME = "cl100k_base"


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    filename: str
    page: int
    chunk_index: int
    text: str
    score: float


async def retrieve(
    *,
    question: str,
    document_ids: list[str] | None,
    top_k: int,
    settings: Settings,
    embeddings: Embeddings | None,
    vectorstore: VectorStore,
    embedding_semaphore: asyncio.Semaphore | None = None,
) -> list[RetrievedChunk]:
    if embeddings is None:
        raise ConfigurationError(
            "LLM and embedding provider credentials are not configured. "
            "Set GOOGLE_API_KEY (Gemini) or OPENAI_API_KEY (OpenAI) in the server environment."
        )
    if document_ids is not None and not document_ids:
        return []

    try:
        if embedding_semaphore is None:
            query_vector = await asyncio.wait_for(
                embeddings.aembed_query(question),
                timeout=settings.embedding_timeout_seconds,
            )
        else:
            async with embedding_semaphore:
                query_vector = await asyncio.wait_for(
                    embeddings.aembed_query(question),
                    timeout=settings.embedding_timeout_seconds,
                )
    except Exception as exc:
        raise LLMError("The embedding request failed. Try again.") from exc
    hits = await vectorstore.query(
        embedding=query_vector,
        k=max(top_k * 3, 12),
        document_ids=document_ids,
    )

    results: list[RetrievedChunk] = []
    seen: set[tuple[str, int, int]] = set()
    requested_ids: set[str] = set(document_ids) if document_ids else set()
    for hit in sorted(hits, key=lambda item: item.score, reverse=True):
        if hit.score < settings.retrieval_score_threshold:
            continue
        metadata = hit.metadata
        document_id = str(metadata.get("document_id", ""))
        if not document_id:
            continue
        # Defense-in-depth: only include results whose document_id is in the requested set.
        if document_ids is not None and document_id not in requested_ids:
            continue
        page = int(metadata.get("page", 0))
        chunk_index = int(metadata.get("chunk_index", 0))
        key = (document_id, page, chunk_index)
        if key in seen:
            continue
        seen.add(key)
        results.append(
            RetrievedChunk(
                document_id=document_id,
                filename=str(metadata.get("filename", "document.pdf")),
                page=page,
                chunk_index=chunk_index,
                text=hit.text,
                score=hit.score,
            )
        )
        if len(results) >= top_k:
            break
    return results


def build_context(
    chunks: list[RetrievedChunk], *, max_tokens: int
) -> tuple[str, list[RetrievedChunk]]:
    encoding = tiktoken.get_encoding(ENCODING_NAME)
    selected: list[RetrievedChunk] = []
    blocks: list[str] = []
    total = 0
    for chunk in chunks:
        block = f"[{len(selected) + 1}] {chunk.filename}, page {chunk.page}\n{chunk.text}"
        tokens = len(encoding.encode(block))
        if selected and total + tokens > max_tokens:
            break
        selected.append(chunk)
        blocks.append(block)
        total += tokens
    return "\n\n".join(blocks), selected
