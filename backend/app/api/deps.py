from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.document_locks import DocumentLocks
from app.db.session import Database
from app.integrations.vectorstore import VectorStore
from app.services.chat import ChatService
from app.services.storage import LocalStorage
from app.workers.ingestion_worker import IngestionWorker


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Database:
    return request.app.state.db


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.db.session() as session:
        yield session


def get_storage(request: Request) -> LocalStorage:
    return request.app.state.storage


def get_vectorstore(request: Request) -> VectorStore:
    return request.app.state.vectorstore


def get_embeddings(request: Request) -> Embeddings | None:
    return request.app.state.embeddings


def get_llm(request: Request) -> BaseChatModel | None:
    return request.app.state.llm


def get_worker(request: Request) -> IngestionWorker | None:
    return request.app.state.worker


def get_document_locks(request: Request) -> DocumentLocks:
    return request.app.state.document_locks


def get_chat_service(request: Request) -> ChatService:
    return ChatService(
        db=request.app.state.db,
        settings=request.app.state.settings,
        embeddings=request.app.state.embeddings,
        llm=request.app.state.llm,
        vectorstore=request.app.state.vectorstore,
        embedding_semaphore=getattr(request.app.state, "embedding_semaphore", None),
        llm_semaphore=getattr(request.app.state, "llm_semaphore", None),
    )
