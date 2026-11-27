from __future__ import annotations

import asyncio
import io
from contextlib import asynccontextmanager

import pytest
from pypdf import PdfWriter
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from app.api.routes import documents as documents_route
from app.core.errors import IngestionError, PdfNoTextError
from app.db.models import Document, IngestionJob, JobStatus
from app.schemas.chat import ChatRequest
from app.services import deletion as deletion_service
from app.services.chat import ChatService
from app.services.ingestion import ingest_document
from app.services.retrieval import retrieve
from app.workers.ingestion_worker import IngestionWorker
from tests.conftest import upload_and_ingest

RISK_TEXT = (
    "Supply chain disruption is the largest operational risk this quarter. "
    "Currency volatility also affects margins across every region."
)
BENEFITS_TEXT = (
    "Employee benefits include comprehensive health insurance and dental coverage. "
    "Paid time off accrues every month and parental leave is available."
)
UNRELATED_TEXT = (
    "The cafeteria menu lists soup, salad, and fruit for lunch today. "
    "The parking garage is located near the north entrance."
)


async def _upload(client, data: bytes, filename: str) -> str:
    response = await client.post(
        "/api/v1/documents", files={"file": (filename, data, "application/pdf")}
    )
    assert response.status_code == 202, response.text
    return response.json()["id"]


async def _ingest(app, document_id: str) -> None:
    await ingest_document(
        document_id=document_id,
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=app.state.vectorstore,
        storage=app.state.storage,
        locks=app.state.document_locks,
    )


async def _jobs(app) -> list[IngestionJob]:
    async with app.state.db.session() as session:
        result = await session.execute(select(IngestionJob))
        return list(result.scalars().all())


async def _chunk_metadata(app, document_id: str) -> list[dict[str, object]]:
    result = app.state.vectorstore._collection.get(
        where={"document_id": document_id}, include=["metadatas"]
    )
    return list(result.get("metadatas") or [])


async def _storage_path(app, document_id: str) -> str | None:
    async with app.state.db.session() as session:
        document = await session.get(Document, document_id)
        return document.storage_path if document is not None else None


def _chat_service(app) -> ChatService:
    return ChatService(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        llm=app.state.llm,
        vectorstore=app.state.vectorstore,
    )


def _worker(app) -> IngestionWorker:
    return IngestionWorker(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        vectorstore=app.state.vectorstore,
        storage=app.state.storage,
        locks=app.state.document_locks,
    )


def _blank_pdf() -> bytes:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    return buffer.getvalue()


class TestMultiplePdfIngestion:
    async def test_multiple_pdfs_have_isolated_chunks_retrieval_and_citations(
        self, client, app, pdf_factory
    ) -> None:
        doc_a = await upload_and_ingest(client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf")
        doc_b = await upload_and_ingest(
            client, app, pdf_factory([BENEFITS_TEXT]), filename="benefits.pdf"
        )
        doc_c = await upload_and_ingest(
            client, app, pdf_factory([UNRELATED_TEXT]), filename="unrelated.pdf"
        )

        assert len({doc_a, doc_b, doc_c}) == 3
        chunk_counts: dict[str, int] = {}
        for document_id, filename in (
            (doc_a, "risk.pdf"),
            (doc_b, "benefits.pdf"),
            (doc_c, "unrelated.pdf"),
        ):
            detail = await client.get(f"/api/v1/documents/{document_id}")
            assert detail.status_code == 200
            body = detail.json()
            assert body["status"] == "ready"
            assert body["filename"] == filename
            assert body["page_count"] == 1
            assert body["chunk_count"] >= 1
            chunk_counts[document_id] = body["chunk_count"]

            metadata = await _chunk_metadata(app, document_id)
            assert metadata
            assert all(item["document_id"] == document_id for item in metadata)

        assert await app.state.vectorstore.count() == sum(chunk_counts.values())

        chunks_a = await retrieve(
            question="supply chain disruption",
            document_ids=[doc_a],
            top_k=10,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
        )
        assert chunks_a
        assert {chunk.document_id for chunk in chunks_a} == {doc_a}

        chunks_ab = await retrieve(
            question="supply chain employee benefits",
            document_ids=[doc_a, doc_b],
            top_k=10,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
        )
        assert {chunk.document_id for chunk in chunks_ab} == {doc_a, doc_b}
        assert doc_c not in {chunk.document_id for chunk in chunks_ab}

        service = _chat_service(app)
        answer_a = await service.answer(
            ChatRequest(question="supply chain disruption", document_ids=[doc_a])
        )
        assert answer_a.citations
        assert {citation.document_id for citation in answer_a.citations} == {doc_a}

        answer_ab = await service.answer(
            ChatRequest(question="supply chain employee benefits", document_ids=[doc_a, doc_b])
        )
        assert answer_ab.citations
        assert {citation.document_id for citation in answer_ab.citations} == {doc_a, doc_b}
        assert doc_c not in {citation.document_id for citation in answer_ab.citations}


class TestDocumentDeletion:
    async def test_deleting_one_document_removes_only_its_chunks_and_citations(
        self, client, app, pdf_factory
    ) -> None:
        doc_a = await upload_and_ingest(client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf")
        doc_b = await upload_and_ingest(
            client, app, pdf_factory([BENEFITS_TEXT]), filename="benefits.pdf"
        )
        doc_c = await upload_and_ingest(
            client, app, pdf_factory([UNRELATED_TEXT]), filename="unrelated.pdf"
        )
        path_a = await _storage_path(app, doc_a)
        count_before = await app.state.vectorstore.count()

        deleted = await client.delete(f"/api/v1/documents/{doc_a}")
        assert deleted.status_code == 204

        assert await app.state.vectorstore.count() == count_before - 1
        assert await _chunk_metadata(app, doc_a) == []
        assert await _chunk_metadata(app, doc_b)
        assert await _chunk_metadata(app, doc_c)

        missing = await client.get(f"/api/v1/documents/{doc_a}")
        assert missing.status_code == 404
        assert missing.json()["code"] == "document_not_found"
        assert path_a is not None
        assert not app.state.storage.path(path_a).exists()

        remaining = await retrieve(
            question="supply chain benefits cafeteria",
            document_ids=[doc_a, doc_b, doc_c],
            top_k=10,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
        )
        assert remaining
        assert doc_a not in {chunk.document_id for chunk in remaining}
        assert {doc_b, doc_c} <= {chunk.document_id for chunk in remaining}

        service = _chat_service(app)
        all_docs_answer = await service.answer(ChatRequest(question="supply chain benefits"))
        assert all_docs_answer.citations
        assert doc_a not in {citation.document_id for citation in all_docs_answer.citations}

        repeated = await client.delete(f"/api/v1/documents/{doc_a}")
        assert repeated.status_code == 404
        assert repeated.json()["code"] == "document_not_found"
        assert await app.state.vectorstore.count() == count_before - 1
        assert await _chunk_metadata(app, doc_b)
        assert await _chunk_metadata(app, doc_c)

    async def test_vector_delete_failure_is_tombstoned_and_recoverable(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        document_id = await upload_and_ingest(
            client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf"
        )
        path = await _storage_path(app, document_id)
        count_before = await app.state.vectorstore.count()

        async def fail_delete(_document_id: str) -> None:
            raise RuntimeError("simulated ChromaDB failure")

        with monkeypatch.context() as patch:
            patch.setattr(app.state.vectorstore, "delete_document", fail_delete)
            response = await client.delete(f"/api/v1/documents/{document_id}")

        assert response.status_code == 202
        assert response.headers["retry-after"] == "5"

        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.status_code == 200
        assert detail.json()["status"] == "deleting"
        assert detail.json()["error_code"] == "vector_delete_failed"
        assert await app.state.vectorstore.count() == count_before
        assert await _chunk_metadata(app, document_id)
        assert path is not None
        assert app.state.storage.path(path).exists()

        answer = await _chat_service(app).answer(ChatRequest(question="supply chain disruption"))
        assert document_id not in {citation.document_id for citation in answer.citations}

        recovered = await client.delete(f"/api/v1/documents/{document_id}")
        assert recovered.status_code == 204
        assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404
        assert await app.state.vectorstore.count() == 0
        assert await _chunk_metadata(app, document_id) == []
        assert path is not None
        assert not app.state.storage.path(path).exists()

    async def test_storage_delete_failure_is_tombstoned_and_recoverable(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        document_id = await upload_and_ingest(
            client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf"
        )
        path = await _storage_path(app, document_id)

        def fail_storage_delete(_relative: str) -> None:
            raise RuntimeError("simulated storage failure")

        with monkeypatch.context() as patch:
            patch.setattr(app.state.storage, "delete", fail_storage_delete)
            response = await client.delete(f"/api/v1/documents/{document_id}")

        assert response.status_code == 202
        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.json()["status"] == "deleting"
        assert detail.json()["error_code"] == "storage_delete_failed"
        assert await app.state.vectorstore.count() == 0
        assert path is not None
        assert app.state.storage.path(path).exists()

        recovered = await client.delete(f"/api/v1/documents/{document_id}")
        assert recovered.status_code == 204
        assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404
        assert path is not None
        assert not app.state.storage.path(path).exists()

    async def test_db_commit_failure_is_tombstoned_and_recoverable(
        self, client, app, pdf_factory
    ) -> None:
        document_id = await upload_and_ingest(
            client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf"
        )
        path = await _storage_path(app, document_id)

        commits = 0

        def fail_second_commit(_session) -> None:
            nonlocal commits
            commits += 1
            if commits == 2:
                raise RuntimeError("simulated SQLite commit failure")

        event.listen(Session, "before_commit", fail_second_commit)
        try:
            response = await client.delete(f"/api/v1/documents/{document_id}")
        finally:
            if event.contains(Session, "before_commit", fail_second_commit):
                event.remove(Session, "before_commit", fail_second_commit)

        assert response.status_code == 202
        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.json()["status"] == "deleting"
        assert detail.json()["error_code"] == "delete_commit_failed"
        assert await app.state.vectorstore.count() == 0
        assert await _chunk_metadata(app, document_id) == []
        assert path is not None
        assert not app.state.storage.path(path).exists()

        recovered = await client.delete(f"/api/v1/documents/{document_id}")
        assert recovered.status_code == 204
        assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404

    async def test_worker_reconciles_tombstoned_deletion(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        document_id = await upload_and_ingest(
            client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf"
        )
        path = await _storage_path(app, document_id)

        async def fail_delete(_document_id: str) -> None:
            raise RuntimeError("simulated ChromaDB failure")

        with monkeypatch.context() as patch:
            patch.setattr(app.state.vectorstore, "delete_document", fail_delete)
            response = await client.delete(f"/api/v1/documents/{document_id}")

        assert response.status_code == 202
        await _worker(app)._reconcile_deletions()

        assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404
        assert await app.state.vectorstore.count() == 0
        assert path is not None
        assert not app.state.storage.path(path).exists()

    async def test_tombstone_commit_failure_skips_external_cleanup(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        document_id = await upload_and_ingest(
            client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf"
        )
        path = await _storage_path(app, document_id)
        count_before = await app.state.vectorstore.count()

        vector_calls = 0
        storage_calls = 0
        original_vector_delete = app.state.vectorstore.delete_document
        original_storage_delete = app.state.storage.delete

        async def counted_vector_delete(requested_id: str) -> None:
            nonlocal vector_calls
            vector_calls += 1
            await original_vector_delete(requested_id)

        def counted_storage_delete(relative: str) -> None:
            nonlocal storage_calls
            storage_calls += 1
            original_storage_delete(relative)

        commits = 0

        def fail_first_commit(_session) -> None:
            nonlocal commits
            commits += 1
            if commits == 1:
                raise RuntimeError("simulated tombstone commit failure")

        monkeypatch.setattr(app.state.vectorstore, "delete_document", counted_vector_delete)
        monkeypatch.setattr(app.state.storage, "delete", counted_storage_delete)
        event.listen(Session, "before_commit", fail_first_commit)
        try:
            # ASGITransport re-raises unhandled route errors; either way the
            # request cannot produce a false 202/204 accepted-deletion response.
            with pytest.raises(RuntimeError, match="simulated tombstone commit failure"):
                await client.delete(f"/api/v1/documents/{document_id}")
        finally:
            if event.contains(Session, "before_commit", fail_first_commit):
                event.remove(Session, "before_commit", fail_first_commit)

        assert commits == 1
        assert vector_calls == 0
        assert storage_calls == 0

        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.status_code == 200
        assert detail.json()["status"] == "ready"
        assert await app.state.vectorstore.count() == count_before
        assert await _chunk_metadata(app, document_id)
        assert path is not None
        assert app.state.storage.path(path).exists()

    async def test_mark_failure_error_keeps_tombstone_recoverable(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        document_id = await upload_and_ingest(
            client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf"
        )
        path = await _storage_path(app, document_id)

        async def fail_vector_delete(_document_id: str) -> None:
            raise RuntimeError("simulated ChromaDB failure")

        original_mark_failure = deletion_service._mark_failure
        mark_calls = 0

        async def fail_once_mark_failure(db, requested_id, *, error_code, error_message) -> None:
            nonlocal mark_calls
            mark_calls += 1
            if mark_calls == 1:
                raise RuntimeError("simulated failure-state persistence failure")
            await original_mark_failure(
                db,
                requested_id,
                error_code=error_code,
                error_message=error_message,
            )

        with monkeypatch.context() as patch:
            patch.setattr(app.state.vectorstore, "delete_document", fail_vector_delete)
            patch.setattr(deletion_service, "_mark_failure", fail_once_mark_failure)
            with pytest.raises(RuntimeError, match="simulated failure-state persistence failure"):
                await client.delete(f"/api/v1/documents/{document_id}")

        assert mark_calls == 1
        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.status_code == 200
        assert detail.json()["status"] == "deleting"
        assert await _chunk_metadata(app, document_id)
        assert path is not None
        assert app.state.storage.path(path).exists()

        recovered = await client.delete(f"/api/v1/documents/{document_id}")
        assert recovered.status_code == 204
        assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404
        assert await app.state.vectorstore.count() == 0
        assert await _chunk_metadata(app, document_id) == []
        assert path is not None
        assert not app.state.storage.path(path).exists()

    async def test_deleting_status_filter_lists_only_tombstones(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        deleting_id = await upload_and_ingest(
            client, app, pdf_factory([RISK_TEXT]), filename="deleting.pdf"
        )
        ready_id = await upload_and_ingest(
            client, app, pdf_factory([BENEFITS_TEXT]), filename="ready.pdf"
        )

        async def fail_vector_delete(_document_id: str) -> None:
            raise RuntimeError("simulated ChromaDB failure")

        with monkeypatch.context() as patch:
            patch.setattr(app.state.vectorstore, "delete_document", fail_vector_delete)
            response = await client.delete(f"/api/v1/documents/{deleting_id}")

        assert response.status_code == 202

        deleting = await client.get("/api/v1/documents", params={"status": "deleting"})
        assert deleting.status_code == 200
        assert deleting.json()["total"] == 1
        assert [item["id"] for item in deleting.json()["items"]] == [deleting_id]
        assert deleting.json()["items"][0]["status"] == "deleting"

        ready = await client.get("/api/v1/documents", params={"status": "ready"})
        assert ready.status_code == 200
        assert ready.json()["total"] == 1
        assert [item["id"] for item in ready.json()["items"]] == [ready_id]


class TestFailedIngestionAndRetry:
    async def test_non_pdf_and_empty_uploads_create_no_document(self, client) -> None:
        invalid = await client.post(
            "/api/v1/documents",
            files={"file": ("invalid.pdf", b"this is not a pdf", "application/pdf")},
        )
        assert invalid.status_code == 415
        assert invalid.json()["code"] == "invalid_file_type"

        empty = await client.post(
            "/api/v1/documents", files={"file": ("empty.pdf", b"", "application/pdf")}
        )
        assert empty.status_code == 415
        assert empty.json()["code"] == "invalid_file_type"

        listing = await client.get("/api/v1/documents")
        assert listing.json()["total"] == 0

    async def test_corrupt_pdf_is_marked_failed_without_chunks(self, client, app) -> None:
        corrupt = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF"
        document_id = await _upload(client, corrupt, "corrupt.pdf")

        with pytest.raises(IngestionError):
            await _ingest(app, document_id)

        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.json()["status"] == "failed"
        assert detail.json()["error_code"] in {"ingestion_failed", "pdf_no_text"}
        assert detail.json()["chunk_count"] is None
        assert await app.state.vectorstore.count() == 0
        path = await _storage_path(app, document_id)
        assert path is not None
        assert app.state.storage.path(path).exists()

    async def test_pdf_without_extractable_text_is_marked_failed(self, client, app) -> None:
        document_id = await _upload(client, _blank_pdf(), "blank.pdf")

        with pytest.raises(PdfNoTextError):
            await _ingest(app, document_id)

        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.json()["status"] == "failed"
        assert detail.json()["error_code"] == "pdf_no_text"
        assert detail.json()["chunk_count"] is None
        assert await app.state.vectorstore.count() == 0

    async def test_failed_embedding_retry_and_ready_retry_behavior(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        document_id = await _upload(client, pdf_factory([RISK_TEXT]), "risk.pdf")
        original = app.state.embeddings.aembed_documents
        calls = 0

        async def fail_once(texts: list[str]) -> list[list[float]]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("simulated embedding outage")
            return await original(texts)

        with monkeypatch.context() as patch:
            patch.setattr(app.state.embeddings, "aembed_documents", fail_once)
            worker = _worker(app)
            assert await worker._process_next() is True

        failed = await client.get(f"/api/v1/documents/{document_id}")
        assert failed.json()["status"] == "failed"
        assert failed.json()["error_code"] == "ingestion_failed"
        assert await app.state.vectorstore.count() == 0

        retried = await client.post(f"/api/v1/documents/{document_id}/retry")
        assert retried.status_code == 202
        assert retried.json()["status"] == "queued"
        assert retried.json()["error_code"] is None

        await _ingest(app, document_id)
        ready = await client.get(f"/api/v1/documents/{document_id}")
        assert ready.json()["status"] == "ready"
        assert ready.json()["chunk_count"] >= 1
        assert await app.state.vectorstore.count() == ready.json()["chunk_count"]

        jobs = await _jobs(app)
        assert len(jobs) == 2
        assert jobs[0].status == JobStatus.FAILED
        assert jobs[1].status == JobStatus.QUEUED

        second_retry = await client.post(f"/api/v1/documents/{document_id}/retry")
        assert second_retry.status_code == 409
        assert second_retry.json()["code"] == "document_not_failed"
        assert len(await _jobs(app)) == 2

    async def test_direct_ingestion_does_not_change_job_status(self, client, app) -> None:
        document_id = await _upload(client, _blank_pdf(), "blank.pdf")

        with pytest.raises(PdfNoTextError):
            await _ingest(app, document_id)

        detail = await client.get(f"/api/v1/documents/{document_id}")
        assert detail.json()["status"] == "failed"
        assert detail.json()["error_code"] == "pdf_no_text"
        jobs = await _jobs(app)
        assert len(jobs) == 1
        assert jobs[0].status == JobStatus.QUEUED


class TestReingestionAndDuplicates:
    async def test_duplicate_upload_is_rejected_for_same_and_renamed_pdf(
        self, client, app, pdf_factory
    ) -> None:
        data = pdf_factory([RISK_TEXT])
        first = await client.post(
            "/api/v1/documents", files={"file": ("original.pdf", data, "application/pdf")}
        )
        assert first.status_code == 202
        document_id = first.json()["id"]

        renamed = await client.post(
            "/api/v1/documents", files={"file": ("renamed.pdf", data, "application/pdf")}
        )
        assert renamed.status_code == 409
        assert renamed.json()["code"] == "duplicate_document"
        assert renamed.json()["existing_document_id"] == document_id

        same_name = await client.post(
            "/api/v1/documents", files={"file": ("original.pdf", data, "application/pdf")}
        )
        assert same_name.status_code == 409
        assert same_name.json()["existing_document_id"] == document_id

        listing = await client.get("/api/v1/documents")
        assert listing.json()["total"] == 1
        assert len(await _jobs(app)) == 1

        await _ingest(app, document_id)
        chunk_count = (await client.get(f"/api/v1/documents/{document_id}")).json()["chunk_count"]
        assert await app.state.vectorstore.count() == chunk_count

        duplicate_after_index = await client.post(
            "/api/v1/documents", files={"file": ("copy.pdf", data, "application/pdf")}
        )
        assert duplicate_after_index.status_code == 409
        assert await app.state.vectorstore.count() == chunk_count

    async def test_reingestion_after_deletion_uses_new_id_without_stale_chunks(
        self, client, app, pdf_factory
    ) -> None:
        data = pdf_factory([BENEFITS_TEXT])
        old_id = await upload_and_ingest(client, app, data, filename="benefits.pdf")
        assert await app.state.vectorstore.count() >= 1

        deleted = await client.delete(f"/api/v1/documents/{old_id}")
        assert deleted.status_code == 204
        assert await app.state.vectorstore.count() == 0

        reupload = await client.post(
            "/api/v1/documents", files={"file": ("benefits.pdf", data, "application/pdf")}
        )
        assert reupload.status_code == 202, reupload.text
        new_id = reupload.json()["id"]
        assert new_id != old_id

        await _ingest(app, new_id)
        detail = await client.get(f"/api/v1/documents/{new_id}")
        assert detail.json()["status"] == "ready"
        assert await app.state.vectorstore.count() == detail.json()["chunk_count"]

        metadata = await _chunk_metadata(app, new_id)
        assert metadata
        assert all(item["document_id"] == new_id for item in metadata)
        assert await _chunk_metadata(app, old_id) == []

        chunks = await retrieve(
            question="employee benefits",
            document_ids=[old_id, new_id],
            top_k=10,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
        )
        assert chunks
        assert {chunk.document_id for chunk in chunks} == {new_id}

    async def test_repeated_sequential_retries_create_one_new_job(
        self, client, app, pdf_factory
    ) -> None:
        failed_id = await _upload(client, _blank_pdf(), "blank.pdf")
        worker = _worker(app)
        assert await worker._process_next() is True
        assert (await client.get(f"/api/v1/documents/{failed_id}")).json()["status"] == "failed"

        document_id = await upload_and_ingest(
            client,
            app,
            pdf_factory(["A page with enough text for a chunk."]),
            filename="ready.pdf",
        )

        jobs_before_retry = await _jobs(app)
        assert len(jobs_before_retry) == 2
        assert jobs_before_retry[0].status == JobStatus.FAILED

        first_retry = await client.post(f"/api/v1/documents/{failed_id}/retry")
        assert first_retry.status_code == 202
        second_retry = await client.post(f"/api/v1/documents/{failed_id}/retry")
        assert second_retry.status_code == 409
        assert second_retry.json()["code"] == "document_not_failed"

        jobs = await _jobs(app)
        assert len(jobs) == 3
        assert sum(job.status == JobStatus.FAILED for job in jobs) == 1
        assert sum(job.status == JobStatus.QUEUED for job in jobs) == 2
        assert await app.state.vectorstore.count() >= 1

        ready_retry = await client.post(f"/api/v1/documents/{document_id}/retry")
        assert ready_retry.status_code == 409
        assert len(await _jobs(app)) == 3


class TestConcurrencyAndReliability:
    async def test_simultaneous_uploads_get_distinct_ids_and_ingest_independently(
        self, client, app, pdf_factory
    ) -> None:
        first_data = pdf_factory([RISK_TEXT])
        second_data = pdf_factory([BENEFITS_TEXT])
        first_response, second_response = await asyncio.gather(
            client.post(
                "/api/v1/documents",
                files={"file": ("risk.pdf", first_data, "application/pdf")},
            ),
            client.post(
                "/api/v1/documents",
                files={"file": ("benefits.pdf", second_data, "application/pdf")},
            ),
        )
        assert first_response.status_code == 202, first_response.text
        assert second_response.status_code == 202, second_response.text
        doc_a = first_response.json()["id"]
        doc_b = second_response.json()["id"]
        assert doc_a != doc_b

        await _ingest(app, doc_a)
        await _ingest(app, doc_b)
        detail_a = (await client.get(f"/api/v1/documents/{doc_a}")).json()
        detail_b = (await client.get(f"/api/v1/documents/{doc_b}")).json()
        assert detail_a["status"] == "ready"
        assert detail_b["status"] == "ready"
        assert await app.state.vectorstore.count() == (
            detail_a["chunk_count"] + detail_b["chunk_count"]
        )

        chunks = await retrieve(
            question="supply chain employee benefits",
            document_ids=[doc_a, doc_b],
            top_k=10,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
        )
        assert {chunk.document_id for chunk in chunks} == {doc_a, doc_b}

    async def test_concurrent_retry_creates_exactly_one_job(self, client, app, monkeypatch) -> None:
        document_id = await _upload(client, _blank_pdf(), "blank.pdf")
        worker = _worker(app)
        assert await worker._process_next() is True
        assert (await client.get(f"/api/v1/documents/{document_id}")).json()["status"] == "failed"

        original_get_document = documents_route.get_document
        both_read = asyncio.Event()
        calls = 0

        async def paused_get_document(session, requested_id: str):
            nonlocal calls
            result = await original_get_document(session, requested_id)
            if requested_id == document_id:
                calls += 1
                if calls <= 2:
                    if calls == 2:
                        both_read.set()
                    await both_read.wait()
            return result

        with monkeypatch.context() as patch:
            patch.setattr(documents_route, "get_document", paused_get_document)
            responses = await asyncio.wait_for(
                asyncio.gather(
                    client.post(f"/api/v1/documents/{document_id}/retry"),
                    client.post(f"/api/v1/documents/{document_id}/retry"),
                ),
                timeout=10,
            )

        assert sorted(response.status_code for response in responses) == [202, 409]
        conflict = next(response for response in responses if response.status_code == 409)
        assert conflict.json()["code"] == "document_not_failed"
        jobs = await _jobs(app)
        assert len(jobs) == 2
        assert sum(job.status == JobStatus.QUEUED for job in jobs) == 1

    async def test_concurrent_identical_uploads_do_not_create_duplicate_records(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        data = pdf_factory([RISK_TEXT])
        original_get_by_hash = documents_route.get_document_by_hash
        both_checked = asyncio.Event()
        calls = 0

        async def paused_get_by_hash(session, sha256: str):
            nonlocal calls
            calls += 1
            if calls <= 2:
                if calls == 2:
                    both_checked.set()
                await both_checked.wait()
                return None
            return await original_get_by_hash(session, sha256)

        with monkeypatch.context() as patch:
            patch.setattr(documents_route, "get_document_by_hash", paused_get_by_hash)
            responses = await asyncio.wait_for(
                asyncio.gather(
                    client.post(
                        "/api/v1/documents",
                        files={"file": ("first.pdf", data, "application/pdf")},
                    ),
                    client.post(
                        "/api/v1/documents",
                        files={"file": ("second.pdf", data, "application/pdf")},
                    ),
                ),
                timeout=10,
            )

        assert sorted(response.status_code for response in responses) == [202, 409]
        accepted = next(response for response in responses if response.status_code == 202)
        conflict = next(response for response in responses if response.status_code == 409)
        assert conflict.json()["code"] == "duplicate_document"
        assert conflict.json()["existing_document_id"] == accepted.json()["id"]

        listing = await client.get("/api/v1/documents")
        assert listing.json()["total"] == 1
        assert len(await _jobs(app)) == 1
        assert len(list(app.state.storage.root.glob("*.pdf"))) == 1
        assert list(app.state.storage.root.glob("*.part")) == []

    async def test_delete_during_processing_does_not_leave_orphan_chunks(
        self, client, app, monkeypatch, pdf_factory
    ) -> None:
        document_id = await _upload(client, pdf_factory([RISK_TEXT]), "race.pdf")
        original_embeddings = app.state.embeddings.aembed_documents
        embeddings_started = asyncio.Event()
        release_embeddings = asyncio.Event()

        async def paused_embeddings(texts: list[str]) -> list[list[float]]:
            embeddings_started.set()
            await release_embeddings.wait()
            return await original_embeddings(texts)

        monkeypatch.setattr(app.state.embeddings, "aembed_documents", paused_embeddings)

        original_hold = app.state.document_locks.hold
        lock_calls = 0
        both_holders = asyncio.Event()

        @asynccontextmanager
        async def tracked_hold(requested_id: str):
            nonlocal lock_calls
            if requested_id == document_id:
                lock_calls += 1
                if lock_calls == 2:
                    both_holders.set()
            async with original_hold(requested_id):
                yield

        monkeypatch.setattr(app.state.document_locks, "hold", tracked_hold)

        ingestion_task = asyncio.create_task(_ingest(app, document_id))
        try:
            await asyncio.wait_for(embeddings_started.wait(), timeout=10)
            delete_task = asyncio.create_task(client.delete(f"/api/v1/documents/{document_id}"))
            await asyncio.wait_for(both_holders.wait(), timeout=10)
        finally:
            release_embeddings.set()

        await asyncio.wait_for(ingestion_task, timeout=10)
        deletion = await asyncio.wait_for(delete_task, timeout=10)

        assert deletion.status_code == 204
        assert (await client.get(f"/api/v1/documents/{document_id}")).status_code == 404
        assert await _chunk_metadata(app, document_id) == []
        assert await app.state.vectorstore.count() == 0
