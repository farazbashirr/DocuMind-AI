from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.core.config import Settings


def build_llm(settings: Settings) -> BaseChatModel | None:
    """Build the chat model for the configured LLM provider.

    Returns ``None`` when the provider's API key is not configured, which lets
    the application degrade gracefully instead of failing at startup.
    """
    api_key = settings.llm_api_key
    if api_key is None:
        return None

    if settings.llm_provider == "google":
        return ChatGoogleGenerativeAI(
            model=settings.chat_model,
            api_key=api_key,
            temperature=0.1,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=api_key,
        temperature=0.1,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
