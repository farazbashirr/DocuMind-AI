from __future__ import annotations

from tests.conftest import app_client


async def test_health(client) -> None:
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert response.headers["x-request-id"]


async def test_ready(client) -> None:
    response = await client.get("/api/v1/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["openai_configured"] is True
    assert body["vectors_indexed"] == 0


async def test_ready_without_provider_keys(settings_factory) -> None:
    settings = settings_factory(openai_api_key=None, google_api_key=None)
    async with app_client(settings) as (_, client):
        response = await client.get("/api/v1/ready")
        assert response.status_code == 503
        body = response.json()
        assert body["code"] == "service_unavailable"
        assert body["openai_configured"] is False


async def test_unknown_route_returns_problem_json(client) -> None:
    response = await client.get("/api/v1/nope")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["code"] == "not_found"
