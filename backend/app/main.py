from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.document_locks import DocumentLocks
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import (
    BodySizeLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from app.core.ratelimit import RateLimiter
from app.db.session import Database
from app.integrations.embeddings import build_embeddings
from app.integrations.llm import build_llm
from app.integrations.vectorstore import VectorStore
from app.services.storage import LocalStorage
from app.workers.ingestion_worker import IngestionWorker

logger = logging.getLogger(__name__)


def _build_chroma_client(settings: Settings, provided: Any | None) -> Any:
    if provided is not None:
        return provided
    chroma_settings = ChromaSettings(anonymized_telemetry=False)
    if settings.chroma_mode == "ephemeral":
        return chromadb.EphemeralClient()
    return chromadb.PersistentClient(path=str(settings.chroma_dir), settings=chroma_settings)


def create_app(
    settings: Settings | None = None,
    *,
    embeddings: Any | None = None,
    llm: Any | None = None,
    chroma_client: Any | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, bool(settings.log_json))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_dirs()
        db = Database(settings.sqlalchemy_url)
        if settings.environment != "production":
            await db.create_all()

        client = _build_chroma_client(settings, chroma_client)
        vectorstore = VectorStore.create(
            client=client,
            collection_name=settings.chroma_collection,
            embedding_model=settings.embedding_model,
            embedding_provider=settings.embedding_provider,
            dimensions=settings.embedding_dimensions,
        )
        resolved_embeddings = embeddings if embeddings is not None else build_embeddings(settings)
        resolved_llm = llm if llm is not None else build_llm(settings)
        storage = LocalStorage(settings.upload_dir)

        app.state.settings = settings
        app.state.db = db
        app.state.vectorstore = vectorstore
        app.state.embeddings = resolved_embeddings
        app.state.llm = resolved_llm
        app.state.storage = storage
        app.state.document_locks = DocumentLocks()
        app.state.worker = None
        app.state.rate_limiter = RateLimiter()
        app.state.embedding_semaphore = asyncio.Semaphore(
            max(1, settings.embedding_max_concurrency)
        )
        app.state.llm_semaphore = asyncio.Semaphore(max(1, settings.llm_max_concurrency))

        worker: IngestionWorker | None = None
        if settings.worker_enabled and resolved_embeddings is not None:
            worker = IngestionWorker(
                db=db,
                settings=settings,
                embeddings=resolved_embeddings,
                vectorstore=vectorstore,
                storage=storage,
                locks=app.state.document_locks,
                embedding_semaphore=app.state.embedding_semaphore,
            )
            await worker.start()
            app.state.worker = worker
        elif settings.worker_enabled:
            logger.warning(
                "ingestion worker disabled: %s API key is not configured",
                settings.embedding_provider,
            )

        logger.info(
            "application started",
            extra={
                "environment": settings.environment,
                "chat_model": settings.chat_model,
                "embedding_model": settings.embedding_model,
                "worker": worker is not None,
            },
        )
        try:
            yield
        finally:
            if worker is not None:
                await worker.stop()
            await db.dispose()
            logger.info("application stopped")

    docs_url = "/docs" if settings.docs_enabled else None
    openapi_url = "/openapi.json" if settings.docs_enabled else None
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
        docs_url=docs_url,
        redoc_url=None,
        openapi_url=openapi_url,
    )

    # Added last = outermost. Security headers wrap CORS so preflight responses
    # get them too; CORS wraps request context so errors also get CORS headers.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_upload_bytes + 1024 * 1024)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )
    app.add_middleware(SecurityHeadersMiddleware)

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        payload = {
            "name": settings.app_name,
            "version": settings.app_version,
        }
        if docs_url:
            payload["docs"] = docs_url
        return payload

    return app


app = create_app()
