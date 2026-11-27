from __future__ import annotations

import pytest

from tests.conftest import app_client, upload_and_ingest


async def test_upload_ingest_list_and_delete(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(
        client,
        app,
        pdf_factory(["Supply chain disruption is the largest risk this quarter."]),
        filename="report.pdf",
    )

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["status"] == "ready"
    assert body["filename"] == "report.pdf"
    assert body["page_count"] == 1
    assert body["chunk_count"] >= 1

    listing = await client.get("/api/v1/documents")
    assert listing.status_code == 200
    payload = listing.json()
    assert payload["total"] == 1
    assert payload["items"][0]["id"] == document_id

    assert await app.state.vectorstore.count() >= 1
    deleted = await client.delete(f"/api/v1/documents/{document_id}")
    assert deleted.status_code == 204
    assert await app.state.vectorstore.count() == 0
    assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404


async def test_duplicate_upload_returns_existing_id(client, pdf_factory) -> None:
    data = pdf_factory(["A unique document about quarterly revenue."])
    first = await client.post(
        "/api/v1/documents", files={"file": ("a.pdf", data, "application/pdf")}
    )
    assert first.status_code == 202

    second = await client.post(
        "/api/v1/documents", files={"file": ("b.pdf", data, "application/pdf")}
    )
    assert second.status_code == 409
    body = second.json()
    assert body["code"] == "duplicate_document"
    assert body["existing_document_id"] == first.json()["id"]


async def test_rejects_non_pdf_bytes(client) -> None:
    response = await client.post(
        "/api/v1/documents",
        files={"file": ("fake.pdf", b"this is not a pdf", "application/pdf")},
    )
    assert response.status_code == 415
    assert response.json()["code"] == "invalid_file_type"


async def test_rejects_wrong_extension(client) -> None:
    response = await client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"%PDF-1.4", "text/plain")},
    )
    assert response.status_code == 415


async def test_rejects_oversized_upload(settings_factory, pdf_factory) -> None:
    settings = settings_factory(max_upload_mb=1)
    payload = b"%PDF-1.4\n" + b"0" * (1_200_000)
    async with app_client(settings) as (_, client):
        response = await client.post(
            "/api/v1/documents",
            files={"file": ("big.pdf", payload, "application/pdf")},
        )
        assert response.status_code == 413
        assert response.json()["code"] == "file_too_large"


async def test_missing_document_returns_404(client) -> None:
    response = await client.get("/api/v1/documents/does-not-exist")
    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"


async def test_retry_requires_failed_document(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(
        client, app, pdf_factory(["A page with enough text for a chunk."])
    )
    response = await client.post(f"/api/v1/documents/{document_id}/retry")
    assert response.status_code == 409
    assert response.json()["code"] == "document_not_failed"


async def test_api_key_is_enforced_when_configured(settings_factory) -> None:
    settings = settings_factory(api_key="top-secret")
    async with app_client(settings) as (_, client):
        denied = await client.get("/api/v1/documents")
        assert denied.status_code == 401
        allowed = await client.get("/api/v1/documents", headers={"X-API-Key": "top-secret"})
        assert allowed.status_code == 200
        assert (await client.get("/api/v1/health")).status_code == 200


@pytest.mark.parametrize("status_filter", ["ready", "failed", "queued"])
async def test_status_filter(client, app, pdf_factory, status_filter) -> None:
    if status_filter == "ready":
        await upload_and_ingest(client, app, pdf_factory(["Filterable text content."]))
    response = await client.get(f"/api/v1/documents?status={status_filter}")
    assert response.status_code == 200
    for item in response.json()["items"]:
        assert item["status"] == status_filter
