from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings


def build_embeddings(settings: Settings) -> Embeddings | None:
    """Build the embedding model for the configured provider.

    Returns ``None`` when the provider's API key is not configured, which lets
    the application degrade gracefully instead of failing at startup.
    """
    api_key = settings.embedding_api_key
    if api_key is None:
        return None

    if settings.embedding_provider == "google":
        # GoogleGenerativeAIEmbeddings exposes no top-level timeout/retry fields.
        # The installed integration forwards client_args to the underlying httpx
        # client, so the httpx timeout (seconds) is the effective client-level
        # bound. SDK-level retry attempts are not explicitly configured here;
        # the service-level asyncio.wait_for() deadline remains the authoritative
        # bound.
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            api_key=api_key,
            output_dimensionality=settings.embedding_dimensions,
            client_args={"timeout": settings.embedding_timeout_seconds},
        )
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        api_key=api_key,
        chunk_size=settings.embedding_batch_size,
        max_retries=settings.llm_max_retries,
        timeout=settings.embedding_timeout_seconds,
    )
