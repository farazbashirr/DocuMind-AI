from __future__ import annotations

from app.core.config import Settings
from app.core.middleware import SECURITY_HEADERS
from tests.conftest import app_client


def _production_settings(settings_factory, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "production",
        "cors_origins": ["https://app.example.com"],
        "embedding_dimensions": 1536,
    }
    values.update(overrides)
    return settings_factory(**values)


def _assert_headers(response) -> None:
    for name, value in SECURITY_HEADERS.items():
        assert response.headers[name] == value


async def test_docs_available_in_test_environment(client) -> None:
    assert (await client.get("/docs")).status_code == 200
    assert (await client.get("/openapi.json")).status_code == 200
    assert (await client.get("/")).json()["docs"] == "/docs"


async def test_docs_disabled_by_default_in_production(settings_factory) -> None:
    settings = _production_settings(settings_factory)
    async with app_client(settings) as (_, client):
        assert (await client.get("/docs")).status_code == 404
        assert (await client.get("/openapi.json")).status_code == 404
        assert "docs" not in (await client.get("/")).json()


async def test_docs_can_be_enabled_in_production(settings_factory) -> None:
    settings = _production_settings(settings_factory, docs_enabled=True)
    async with app_client(settings) as (_, client):
        assert (await client.get("/docs")).status_code == 200
        assert (await client.get("/openapi.json")).status_code == 200


async def test_security_headers_on_success_and_error(client) -> None:
    ok = await client.get("/api/v1/health")
    assert ok.status_code == 200
    _assert_headers(ok)

    missing = await client.get("/api/v1/nope")
    assert missing.status_code == 404
    assert missing.headers["content-type"].startswith("application/problem+json")
    _assert_headers(missing)


async def test_security_headers_on_cors_preflight(client) -> None:
    response = await client.options(
        "/api/v1/chat",
        headers={
            "origin": "http://localhost:5173",
            "access-control-request-method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    _assert_headers(response)


async def test_cors_still_exposes_request_headers(client) -> None:
    response = await client.get("/api/v1/health", headers={"origin": "http://localhost:5173"})
    exposed = response.headers["access-control-expose-headers"]
    assert "X-Request-ID" in exposed
    assert "Retry-After" in exposed


async def test_security_headers_on_sse_stream(client) -> None:
    response = await client.post("/api/v1/chat/stream", json={"question": "Hello?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    _assert_headers(response)


async def test_security_headers_on_accepted_and_no_content(client, pdf_factory) -> None:
    created = await client.post(
        "/api/v1/documents",
        files={"file": ("headers.pdf", pdf_factory(["Document body text."]), "application/pdf")},
    )
    assert created.status_code == 202
    _assert_headers(created)

    deleted = await client.delete(f"/api/v1/documents/{created.json()['id']}")
    assert deleted.status_code == 204
    _assert_headers(deleted)


async def test_security_headers_on_early_size_rejection(settings_factory) -> None:
    settings = settings_factory(max_upload_mb=1)
    async with app_client(settings) as (_, client):
        response = await client.post(
            "/api/v1/documents",
            content=b"x" * (3 * 1024 * 1024),
            headers={"content-type": "application/octet-stream"},
        )
        assert response.status_code == 413
        _assert_headers(response)
