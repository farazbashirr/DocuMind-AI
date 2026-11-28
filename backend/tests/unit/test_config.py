from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _production_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "production",
        "llm_provider": "google",
        "embedding_provider": "google",
        "google_api_key": "test-key",
        "embedding_dimensions": 1536,
        "cors_origins": ["https://app.example.com"],
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def test_docs_enabled_by_default_outside_production() -> None:
    assert Settings(environment="development").docs_enabled is True
    assert Settings(environment="test").docs_enabled is True


def test_docs_disabled_by_default_in_production() -> None:
    assert _production_settings().docs_enabled is False


def test_docs_can_be_explicitly_configured() -> None:
    assert _production_settings(docs_enabled=True).docs_enabled is True
    assert Settings(environment="development", docs_enabled=False).docs_enabled is False


def test_production_cors_accepts_https_origins() -> None:
    origins = ["https://app.example.com", "https://admin.example.com:8443"]
    assert _production_settings(cors_origins=origins).cors_origins == origins


def test_production_cors_allows_empty_origin_list() -> None:
    assert _production_settings(cors_origins=[]).cors_origins == []


def test_production_cors_accepts_empty_compose_value() -> None:
    settings = Settings(
        environment="production",
        cors_origins="",
        google_api_key="test-key",
    )
    assert settings.cors_origins == []


def test_production_cors_rejects_wildcard() -> None:
    with pytest.raises(ValidationError, match="Wildcard CORS origins"):
        _production_settings(cors_origins=["*"])


def test_production_cors_rejects_embedded_wildcard() -> None:
    with pytest.raises(ValidationError, match="Wildcard CORS origins"):
        _production_settings(cors_origins=["https://*.example.com"])


def test_production_cors_rejects_http_origin() -> None:
    with pytest.raises(ValidationError, match="absolute HTTPS URLs"):
        _production_settings(cors_origins=["http://app.example.com"])


def test_production_cors_rejects_origin_without_scheme() -> None:
    with pytest.raises(ValidationError, match="absolute HTTPS URLs"):
        _production_settings(cors_origins=["app.example.com"])


def test_development_cors_preserves_localhost_http() -> None:
    settings = Settings(environment="development", cors_origins=["http://localhost:5173"])
    assert settings.cors_origins == ["http://localhost:5173"]
