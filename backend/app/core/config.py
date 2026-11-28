from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> repo root
BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime configuration. Secrets are wrapped so they never appear in repr/logs."""

    model_config = SettingsConfigDict(
        env_file=(BASE_DIR / ".env", Path(".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App
    app_name: str = "DocuMind AI"
    app_version: str = "0.1.0"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    api_prefix: str = "/api/v1"
    # Interactive docs are a development convenience. Production starts with them
    # disabled unless DOCS_ENABLED=true is explicitly configured.
    docs_enabled: bool | None = None
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    # Auth (optional in the single-tenant MVP)
    api_key: SecretStr | None = None

    # Storage
    data_dir: Path = BASE_DIR / "data"
    database_url: str | None = None
    chroma_mode: Literal["persistent", "ephemeral"] = "persistent"
    chroma_collection: str = "documents"

    # LLM / embedding provider selection. Defaults to Google Gemini.
    llm_provider: Literal["google", "openai"] = "google"
    embedding_provider: Literal["google", "openai"] = "google"

    # Google Gemini API key (used when the matching provider is "google").
    google_api_key: SecretStr | None = None

    # OpenAI API key (used when the matching provider is "openai"; optional fallback).
    openai_api_key: SecretStr | None = None

    # Model IDs are configurable so they can be changed without code edits.
    chat_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 1536
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    llm_max_concurrency: int = 4
    llm_streaming_timeout_seconds: float = Field(default=120.0, gt=0)
    embedding_timeout_seconds: float = Field(default=60.0, gt=0)
    embedding_max_concurrency: int = Field(default=4, ge=1)
    ingestion_job_timeout_seconds: float = Field(default=300.0, gt=0)

    # Ingestion / RAG
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    min_chunk_tokens: int = 24
    max_chunks_per_document: int = 2000
    embedding_batch_size: int = 100
    ingestion_max_attempts: int = 3
    retrieval_top_k: int = 8
    retrieval_score_threshold: float = 0.25
    max_context_tokens: int = 6000
    max_history_messages: int = 12

    # Limits
    max_upload_mb: int = 25
    max_pdf_pages: int = 500
    max_question_chars: int = 2000
    chat_rate_limit_per_minute: int = 60
    upload_rate_limit_per_hour: int = 20
    rate_limit_enabled: bool = True

    # Trusted proxy IPs - when set, X-Forwarded-For header is only trusted
    # if the request originates from one of these IPs. This prevents spoofing
    # while supporting reverse proxy deployments.
    trusted_proxy_ips: list[str] | None = None

    # Runtime
    worker_enabled: bool = True
    log_level: str = "INFO"
    log_json: bool | None = None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                return value
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    @field_validator("log_level")
    @classmethod
    def _normalize_level(cls, value: str) -> str:
        return value.upper()

    @field_validator("embedding_dimensions")
    @classmethod
    def _validate_dimensions(cls, value: int, info: Any) -> int:
        data = info.data or {}
        environment = data.get("environment", "development")
        provider = data.get("embedding_provider")
        if environment == "production" and provider == "google" and not (128 <= value <= 3072):
            raise ValueError(
                "EMBEDDING_DIMENSIONS must be between 128 and 3072 for Google embeddings"
            )
        return value

    @model_validator(mode="after")
    def _validate(self) -> Settings:
        if self.log_json is None:
            object.__setattr__(self, "log_json", self.environment == "production")
        if self.docs_enabled is None:
            object.__setattr__(self, "docs_enabled", self.environment != "production")
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if self.environment == "production":
            if self.llm_provider == "google" and self.google_api_key is None:
                raise ValueError(
                    "GOOGLE_API_KEY is required in production when LLM_PROVIDER=google"
                )
            if self.llm_provider == "openai" and self.openai_api_key is None:
                raise ValueError(
                    "OPENAI_API_KEY is required in production when LLM_PROVIDER=openai"
                )
            if self.embedding_provider == "google" and self.google_api_key is None:
                raise ValueError(
                    "GOOGLE_API_KEY is required in production when EMBEDDING_PROVIDER=google"
                )
            if self.embedding_provider == "openai" and self.openai_api_key is None:
                raise ValueError(
                    "OPENAI_API_KEY is required in production when EMBEDDING_PROVIDER=openai"
                )
            if any("*" in origin for origin in self.cors_origins):
                raise ValueError("Wildcard CORS origins are not allowed in production")
            for origin in self.cors_origins:
                parsed = urlparse(origin)
                if parsed.scheme != "https" or not parsed.netloc:
                    raise ValueError(
                        f"CORS origins must be absolute HTTPS URLs in production: {origin!r}"
                    )
            if self.debug:
                raise ValueError("DEBUG must be false in production")
        return self

    @property
    def llm_api_key(self) -> SecretStr | None:
        """API key for the configured LLM provider."""
        if self.llm_provider == "google":
            return self.google_api_key
        return self.openai_api_key

    @property
    def embedding_api_key(self) -> SecretStr | None:
        """API key for the configured embedding provider."""
        if self.embedding_provider == "google":
            return self.google_api_key
        return self.openai_api_key

    @property
    def provider_configured(self) -> bool:
        """True when both the LLM and embedding providers have a configured key."""
        return self.llm_api_key is not None and self.embedding_api_key is not None

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite+aiosqlite:///{(self.data_dir / 'app.db').as_posix()}"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def openai_configured(self) -> bool:
        """Backward-compatible alias: OpenAI key is present."""
        return self.openai_api_key is not None

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        if self.chroma_mode == "persistent":
            self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
