from __future__ import annotations

import pytest
from chromadb import EphemeralClient

from app.integrations.vectorstore import VectorStore
from app.services.retrieval import retrieve
from tests.conftest import DIMENSIONS, FakeEmbeddings


@pytest.mark.asyncio
async def test_retrieval_filters_by_score_and_document(settings_factory) -> None:
    settings = settings_factory(retrieval_score_threshold=0.0)
    embeddings = FakeEmbeddings()
    store = VectorStore.create(
        client=EphemeralClient(),
        collection_name="retrieval",
        embedding_model="fake",
        embedding_provider="fake",
        dimensions=DIMENSIONS,
    )
    texts = [
        "supply chain disruption is the largest risk",
        "currency volatility affects margins",
        "the cafeteria menu changed",
    ]
    vectors = await embeddings.aembed_documents(texts)
    await store.upsert(
        ids=["d1:0", "d1:1", "d2:0"],
        texts=texts,
        metadatas=[
            {"document_id": "d1", "filename": "a.pdf", "page": 1, "chunk_index": 0},
            {"document_id": "d1", "filename": "a.pdf", "page": 2, "chunk_index": 1},
            {"document_id": "d2", "filename": "b.pdf", "page": 1, "chunk_index": 0},
        ],
        embeddings=vectors,
    )

    results = await retrieve(
        question="supply chain risk",
        document_ids=["d1"],
        top_k=5,
        settings=settings,
        embeddings=embeddings,
        vectorstore=store,
    )
    assert results
    assert all(result.document_id == "d1" for result in results)
    assert results[0].page == 1

    none = await retrieve(
        question="supply chain risk",
        document_ids=[],
        top_k=5,
        settings=settings,
        embeddings=embeddings,
        vectorstore=store,
    )
    assert none == []


def test_context_budget_trims_chunks() -> None:
    from app.services.retrieval import RetrievedChunk, build_context

    chunks = [
        RetrievedChunk(
            document_id="d1",
            filename="a.pdf",
            page=index,
            chunk_index=index,
            text="word " * 200,
            score=0.9,
        )
        for index in range(1, 4)
    ]
    context, selected = build_context(chunks, max_tokens=120)
    assert len(selected) == 1
    assert "[1] a.pdf, page 1" in context
