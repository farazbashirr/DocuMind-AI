from __future__ import annotations

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import ValidationError

from app.core.config import Settings
from app.integrations.embeddings import build_embeddings
from app.integrations.llm import build_llm


def test_build_llm_google_when_configured() -> None:
    settings = Settings(
        environment="test",
        llm_provider="google",
        google_api_key="test-key",
        chat_model="gemini-2.5-flash",
    )
    llm = build_llm(settings)
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model == "gemini-2.5-flash"


def test_build_llm_openai_when_configured() -> None:
    settings = Settings(
        environment="test",
        llm_provider="openai",
        openai_api_key="test-key",
        chat_model="gpt-4.1-mini",
    )
    llm = build_llm(settings)
    assert isinstance(llm, ChatOpenAI)
    assert llm.model == "gpt-4.1-mini"


def test_build_llm_returns_none_without_key() -> None:
    settings = Settings(
        environment="test",
        llm_provider="google",
        google_api_key=None,
    )
    assert build_llm(settings) is None


def test_build_embeddings_google_when_configured() -> None:
    settings = Settings(
        environment="test",
        embedding_provider="google",
        google_api_key="test-key",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=1536,
    )
    embeddings = build_embeddings(settings)
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)
    assert embeddings.model == "gemini-embedding-001"
    assert embeddings.output_dimensionality == 1536


def test_build_embeddings_openai_when_configured() -> None:
    settings = Settings(
        environment="test",
        embedding_provider="openai",
        openai_api_key="test-key",
        embedding_model="text-embedding-3-small",
        embedding_dimensions=1536,
    )
    embeddings = build_embeddings(settings)
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == "text-embedding-3-small"
    assert embeddings.dimensions == 1536


def test_build_embeddings_returns_none_without_key() -> None:
    settings = Settings(
        environment="test",
        embedding_provider="google",
        google_api_key=None,
    )
    assert build_embeddings(settings) is None


def test_invalid_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(llm_provider="bad")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(embedding_provider="bad")  # type: ignore[arg-type]


def test_production_requires_google_key() -> None:
    with pytest.raises(ValueError, match="GOOGLE_API_KEY is required in production"):
        Settings(
            environment="production",
            llm_provider="google",
            embedding_provider="google",
            google_api_key=None,
        )


def test_production_requires_openai_key_when_selected() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY is required in production"):
        Settings(
            environment="production",
            llm_provider="openai",
            embedding_provider="openai",
            openai_api_key=None,
        )


def test_google_dimensions_out_of_range_rejected_in_production() -> None:
    with pytest.raises(ValueError, match="EMBEDDING_DIMENSIONS must be between 128 and 3072"):
        Settings(
            environment="production",
            embedding_provider="google",
            google_api_key="test-key",
            llm_provider="google",
            embedding_dimensions=9999,
        )


def test_provider_configured_property() -> None:
    configured = Settings(
        environment="test",
        llm_provider="google",
        embedding_provider="google",
        google_api_key="test-key",
        openai_api_key=None,
    )
    assert configured.provider_configured is True
    assert configured.openai_configured is False

    missing = Settings(
        environment="test",
        llm_provider="google",
        embedding_provider="google",
        google_api_key=None,
        openai_api_key=None,
    )
    assert missing.provider_configured is False
