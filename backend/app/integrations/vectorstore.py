from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import anyio
import chromadb
from langchain_chroma import Chroma

from app.core.errors import ConfigurationError

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class VectorHit:
    text: str
    metadata: dict[str, Any]
    score: float


class VectorStore:
    """Thin Chroma wrapper.

    Writes use deterministic IDs and explicit embeddings so re-indexing is idempotent.
    Reads use cosine distance converted to a similarity score (1 - distance).
    """

    def __init__(
        self,
        store: Chroma,
        *,
        embedding_model: str,
        embedding_provider: str,
        dimensions: int,
    ) -> None:
        self._store = store
        self._collection = store._collection
        self.embedding_model = embedding_model
        self.embedding_provider = embedding_provider
        self.dimensions = dimensions
        self._check_metadata()

    @classmethod
    def create(
        cls,
        *,
        client: chromadb.ClientAPI,
        collection_name: str,
        embedding_model: str,
        embedding_provider: str,
        dimensions: int,
    ) -> VectorStore:
        store = Chroma(
            client=client,
            collection_name=collection_name,
            embedding_function=None,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        return cls(
            store,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
            dimensions=dimensions,
        )

    def _check_metadata(self) -> None:
        metadata = dict(self._collection.metadata or {})
        stored_model = metadata.get("embedding_model")
        stored_dimensions = metadata.get("dimensions")
        stored_provider = metadata.get("embedding_provider")
        if stored_provider and stored_provider != self.embedding_provider:
            raise ConfigurationError(
                "The vector collection was built with a different embedding provider. "
                "Re-index or recreate the collection.",
                code="embedding_mismatch",
            )
        if stored_model and stored_model != self.embedding_model:
            raise ConfigurationError(
                "The vector collection was built with a different embedding model. "
                "Re-index or recreate the collection.",
                code="embedding_mismatch",
            )
        if stored_dimensions and int(stored_dimensions) != self.dimensions:
            raise ConfigurationError(
                "The vector collection was built with different embedding dimensions. "
                "Re-index or recreate the collection.",
                code="embedding_mismatch",
            )
        if not metadata:
            self._collection.modify(
                metadata={
                    "embedding_model": self.embedding_model,
                    "embedding_provider": self.embedding_provider,
                    "dimensions": self.dimensions,
                    "schema_version": _SCHEMA_VERSION,
                }
            )

    async def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        await anyio.to_thread.run_sync(
            lambda: self._collection.upsert(
                ids=ids,
                embeddings=embeddings,  # type: ignore[arg-type]
                documents=texts,
                metadatas=metadatas,  # type: ignore[arg-type]
            )
        )

    async def delete_document(self, document_id: str) -> None:
        await anyio.to_thread.run_sync(
            lambda: self._collection.delete(where={"document_id": document_id})
        )

    async def query(
        self,
        *,
        embedding: list[float],
        k: int,
        document_ids: list[str] | None = None,
    ) -> list[VectorHit]:
        where = {"document_id": {"$in": list(document_ids)}} if document_ids is not None else None
        if document_ids is not None and not document_ids:
            return []

        result = await anyio.to_thread.run_sync(
            lambda: self._collection.query(
                query_embeddings=[embedding],  # type: ignore[arg-type]
                n_results=k,
                where=where,  # type: ignore[arg-type]
                include=["documents", "metadatas", "distances"],
            )
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[VectorHit] = []
        for text, metadata, distance in zip(documents, metadatas, distances, strict=False):
            if text is None:
                continue
            hits.append(
                VectorHit(
                    text=text,
                    metadata=dict(metadata or {}),
                    score=1.0 - float(distance),
                )
            )
        return hits

    async def count(self) -> int:
        return int(await anyio.to_thread.run_sync(self._collection.count))
