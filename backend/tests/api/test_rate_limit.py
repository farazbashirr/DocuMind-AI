from __future__ import annotations

from tests.conftest import app_client


async def test_chat_rate_limit(settings_factory) -> None:
    settings = settings_factory(rate_limit_enabled=True, chat_rate_limit_per_minute=2)
    async with app_client(settings) as (_, client):
        first = await client.post("/api/v1/chat", json={"question": "One?"})
        second = await client.post("/api/v1/chat", json={"question": "Two?"})
        third = await client.post("/api/v1/chat", json={"question": "Three?"})

        assert first.status_code == 200
        assert second.status_code == 200
        assert third.status_code == 429
        body = third.json()
        assert body["code"] == "rate_limited"
        assert body["retry_after"] >= 1


async def test_upload_rate_limit(settings_factory, pdf_factory) -> None:
    settings = settings_factory(rate_limit_enabled=True, upload_rate_limit_per_hour=1)
    async with app_client(settings) as (_, client):
        first = await client.post(
            "/api/v1/documents",
            files={"file": ("a.pdf", pdf_factory(["First document text."]), "application/pdf")},
        )
        second = await client.post(
            "/api/v1/documents",
            files={"file": ("b.pdf", pdf_factory(["Second document text."]), "application/pdf")},
        )

        assert first.status_code == 202
        assert second.status_code == 429
        assert second.json()["code"] == "rate_limited"


async def test_rate_limit_disabled_by_default(client) -> None:
    for _ in range(5):
        response = await client.post("/api/v1/chat", json={"question": "Hello?"})
        assert response.status_code == 200
