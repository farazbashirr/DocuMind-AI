from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from app.core.errors import PdfEncryptedError, PdfNoTextError
from app.services.ingestion import ingest_document
from tests.conftest import upload_and_ingest


async def _upload(client, data: bytes, filename: str) -> str:
    response = await client.post(
        "/api/v1/documents", files={"file": (filename, data, "application/pdf")}
    )
    assert response.status_code == 202, response.text
    return response.json()["id"]


async def test_reindex_is_idempotent(client, app, pdf_factory) -> None:
    data = pdf_factory(["Alpha content about revenue and growth. " * 20])
    document_id = await upload_and_ingest(client, app, data)

    detail = await client.get(f"/api/v1/documents/{document_id}")
    first_count = detail.json()["chunk_count"]
    assert await app.state.vectorstore.count() == first_count

    await ingest_document(
        document_id=document_id,
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=app.state.vectorstore,
        storage=app.state.storage,
    )
    assert await app.state.vectorstore.count() == first_count


async def test_encrypted_pdf_is_marked_failed(client, app, pdf_factory) -> None:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    writer.write(buffer)

    document_id = await _upload(client, buffer.getvalue(), "locked.pdf")
    with pytest.raises(PdfEncryptedError):
        await ingest_document(
            document_id=document_id,
            db=app.state.db,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
            storage=app.state.storage,
        )

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "failed"
    assert detail.json()["error_code"] == "pdf_encrypted"


async def test_pdf_without_text_is_marked_failed(client, app) -> None:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)

    document_id = await _upload(client, buffer.getvalue(), "blank.pdf")
    with pytest.raises(PdfNoTextError):
        await ingest_document(
            document_id=document_id,
            db=app.state.db,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
            storage=app.state.storage,
        )

    detail = await client.get(f"/api/v1/documents/{document_id}")
    assert detail.json()["status"] == "failed"
    assert detail.json()["error_code"] == "pdf_no_text"


async def test_retry_failed_document_requeues(client, app) -> None:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)

    document_id = await _upload(client, buffer.getvalue(), "blank.pdf")
    with pytest.raises(PdfNoTextError):
        await ingest_document(
            document_id=document_id,
            db=app.state.db,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
            storage=app.state.storage,
        )

    retried = await client.post(f"/api/v1/documents/{document_id}/retry")
    assert retried.status_code == 202
    assert retried.json()["status"] == "queued"
    assert retried.json()["error_code"] is None


async def test_document_file_endpoint_serves_pdf(client, app, pdf_factory) -> None:
    data = pdf_factory(["A document that can be downloaded."])
    document_id = await upload_and_ingest(client, app, data)
    response = await client.get(f"/api/v1/documents/{document_id}/file")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF-")
