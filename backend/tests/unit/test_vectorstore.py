from __future__ import annotations

import pytest
from chromadb import EphemeralClient

from app.core.errors import ConfigurationError
from app.integrations.vectorstore import VectorStore
from tests.conftest import DIMENSIONS, FakeEmbeddings


@pytest.mark.asyncio
async def test_upsert_is_idempotent_and_filters_by_document() -> None:
    embeddings = FakeEmbeddings()
    store = VectorStore.create(
        client=EphemeralClient(),
        collection_name="test",
        embedding_model="fake",
        embedding_provider="fake",
        dimensions=DIMENSIONS,
    )
    texts = ["alpha revenue growth", "beta supply chain risk", "gamma unrelated"]
    vectors = await embeddings.aembed_documents(texts)
    metadata = [
        {"document_id": "doc-1", "filename": "a.pdf", "page": 1, "chunk_index": 0},
        {"document_id": "doc-1", "filename": "a.pdf", "page": 2, "chunk_index": 1},
        {"document_id": "doc-2", "filename": "b.pdf", "page": 1, "chunk_index": 0},
    ]
    ids = ["doc-1:0", "doc-1:1", "doc-2:0"]

    await store.upsert(ids=ids, texts=texts, metadatas=metadata, embeddings=vectors)
    await store.upsert(ids=ids, texts=texts, metadatas=metadata, embeddings=vectors)
    assert await store.count() == 3

    query = await embeddings.aembed_query("supply chain risk")
    hits = await store.query(embedding=query, k=10, document_ids=["doc-1"])
    assert {hit.metadata["document_id"] for hit in hits} == {"doc-1"}
    assert hits[0].metadata["page"] == 2

    await store.delete_document("doc-1")
    assert await store.count() == 1


@pytest.mark.asyncio
async def test_rejects_embedding_model_mismatch() -> None:
    client = EphemeralClient()
    VectorStore.create(
        client=client,
        collection_name="mismatch",
        embedding_model="model-a",
        embedding_provider="prov-a",
        dimensions=DIMENSIONS,
    )
    with pytest.raises(ConfigurationError):
        VectorStore.create(
            client=client,
            collection_name="mismatch",
            embedding_model="model-b",
            embedding_provider="prov-a",
            dimensions=DIMENSIONS,
        )


@pytest.mark.asyncio
async def test_rejects_embedding_provider_mismatch() -> None:
    client = EphemeralClient()
    VectorStore.create(
        client=client,
        collection_name="provider-mismatch",
        embedding_model="model-a",
        embedding_provider="openai",
        dimensions=DIMENSIONS,
    )
    with pytest.raises(ConfigurationError):
        VectorStore.create(
            client=client,
            collection_name="provider-mismatch",
            embedding_model="model-a",
            embedding_provider="google",
            dimensions=DIMENSIONS,
        )
