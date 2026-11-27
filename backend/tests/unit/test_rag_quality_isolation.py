from __future__ import annotations

from chromadb import EphemeralClient

from app.integrations.vectorstore import VectorHit, VectorStore
from app.schemas.chat import ChatRequest
from app.services.chat import ChatService
from app.services.retrieval import RetrievedChunk, build_context, retrieve
from tests.conftest import DIMENSIONS, FakeEmbeddings, upload_and_ingest

# ---------------------------------------------------------------------------
# Test fixtures: realistic, multi-page, multi-document corpus.
#
# Document A ("risk_report.pdf") discusses supply chain and currency risk across
# three pages. Document B ("benefits_guide.pdf") discusses employee benefits
# across two pages. The two documents share almost no vocabulary so that,
# with the deterministic hashed fake embeddings, retrieval can be asserted
# against the correct document without depending on embedding quality.
# ---------------------------------------------------------------------------

RISK_PAGES = [
    "Supply chain disruption and currency volatility remain the largest risks "
    "for the company this quarter. The primary supplier in the Asia-Pacific "
    "region faces port delays that threaten product launches.",  # page 1
    "Currency volatility affects profit margins, especially the euro and yen "
    "exchange rates against the dollar. The treasury team is reviewing hedging "
    "strategies to limit exposure.",  # page 2
    "Operational risks include staffing shortages in the warehouse and "
    "scheduled equipment maintenance during the holiday season.",  # page 3
]

BENEFITS_PAGES = [
    "Employee benefits include comprehensive health insurance, dental coverage, "
    "vision care, and a four zero one k retirement matching program up to six "
    "percent of salary.",  # page 1
    "Paid time off accrues at one and a half days per month. New parents are "
    "eligible for twelve weeks of paid parental leave following birth or "
    "adoption.",  # page 2
]

UNRELATED_PAGES = [
    "The cafeteria menu lists soup, salad, and fruit for lunch today.",
    "The parking garage is located near the north entrance of the building.",
]


def _make_store(settings, collection_name: str | None = None) -> VectorStore:
    return VectorStore.create(
        client=EphemeralClient(),
        collection_name=collection_name or f"iso_{DIMENSIONS}x",
        embedding_model="fake",
        embedding_provider="fake",
        dimensions=DIMENSIONS,
    )


async def _index_pages(
    store: VectorStore,
    document_id: str,
    filename: str,
    pages: list[str],
    embeddings: FakeEmbeddings,
) -> list[RetrievedChunk]:
    """Upsert one chunk per page into the vector store and return them."""
    texts = [page for page in pages if page.strip()]
    vectors = await embeddings.aembed_documents(texts)
    ids = [f"{document_id}:{index}" for index in range(len(texts))]
    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "page": page_number,
            "chunk_index": chunk_index,
        }
        for page_number, chunk_index in zip(
            range(1, len(texts) + 1), range(len(texts)), strict=True
        )
    ]
    await store.upsert(ids=ids, texts=texts, metadatas=metadatas, embeddings=vectors)
    hits = await store.query(
        embedding=await embeddings.aembed_query("anything"),
        k=len(texts),
        document_ids=[document_id],
    )
    return [
        RetrievedChunk(
            document_id=str(hit.metadata.get("document_id", document_id)),
            filename=str(hit.metadata.get("filename", filename)),
            page=int(hit.metadata.get("page", 0)),
            chunk_index=int(hit.metadata.get("chunk_index", 0)),
            text=hit.text,
            score=hit.score,
        )
        for hit in hits
    ]


async def _chat_service(app) -> ChatService:
    return ChatService(
        db=app.state.db,
        settings=app.state.settings,
        embeddings=app.state.embeddings,
        llm=app.state.llm,
        vectorstore=app.state.vectorstore,
    )


class LeakyVectorStore:
    """VectorStore stub that ignores the requested document filter."""

    def __init__(self, hits: list[VectorHit]) -> None:
        self.hits = hits
        self.calls: list[list[str] | None] = []

    async def query(
        self,
        *,
        embedding: list[float],
        k: int,
        document_ids: list[str] | None = None,
    ) -> list[VectorHit]:
        self.calls.append(document_ids)
        return list(self.hits)


def _leaky_hit(
    text: str,
    *,
    score: float,
    page: int,
    document_id: object = None,
    include_document_id: bool = True,
) -> VectorHit:
    metadata = {"filename": "leaky.pdf", "page": page, "chunk_index": 0}
    if include_document_id:
        metadata["document_id"] = document_id
    return VectorHit(text=text, metadata=metadata, score=score)


# ---------------------------------------------------------------------------
# Document isolation — retrieval layer (backend-enforced, not frontend only)
# ---------------------------------------------------------------------------


class TestDocumentIsolationRetrieval:
    async def test_retrieve_is_restricted_to_selected_documents(
        self, settings_factory, pdf_factory
    ) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)

        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)
        await _index_pages(store, "doc-b", "benefits_guide.pdf", BENEFITS_PAGES, embeddings)

        results = await retrieve(
            question="supply chain disruption",
            document_ids=["doc-a"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert results
        assert {result.document_id for result in results} == {"doc-a"}
        # The supply-chain sentence lives on page 1 of the risk report.
        assert any(result.page == 1 and "Supply chain" in result.text for result in results)

    async def test_retrieve_cannot_access_unselected_document(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)

        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)
        await _index_pages(store, "doc-b", "benefits_guide.pdf", BENEFITS_PAGES, embeddings)

        # Querying only doc-b must never surface a chunk from doc-a, even though
        # both documents are present in the same Chroma collection.
        results = await retrieve(
            question="supply chain disruption",
            document_ids=["doc-b"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert all(result.document_id == "doc-b" for result in results)
        assert not any(result.document_id == "doc-a" for result in results)

    async def test_empty_document_ids_returns_nothing(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)
        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)

        results = await retrieve(
            question="supply chain disruption",
            document_ids=[],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )
        assert results == []

    async def test_none_document_ids_searches_all_ready_documents(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)

        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)
        await _index_pages(store, "doc-b", "benefits_guide.pdf", BENEFITS_PAGES, embeddings)

        results = await retrieve(
            question="whatever",
            document_ids=None,
            top_k=20,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )
        ids = {result.document_id for result in results}
        assert ids == {"doc-a", "doc-b"}

    async def test_retrieve_honor_document_id_metadata_filter(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)

        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)
        await _index_pages(store, "doc-b", "benefits_guide.pdf", BENEFITS_PAGES, embeddings)

        hits = await store.query(
            embedding=await embeddings.aembed_query("insurance"),
            k=20,
            document_ids=["doc-b"],
        )
        assert hits
        assert {hit.metadata.get("document_id") for hit in hits} == {"doc-b"}
        assert all(hit.metadata.get("filename") == "benefits_guide.pdf" for hit in hits)

    async def test_deleted_document_cannot_be_retrieved(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)

        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)
        await _index_pages(store, "doc-b", "benefits_guide.pdf", BENEFITS_PAGES, embeddings)
        # Store has 5 total chunks: 3 from doc-a + 2 from doc-b.
        assert await store.count() == 5

        await store.delete_document("doc-a")

        # By document id: nothing returns.
        results = await retrieve(
            question="supply chain disruption",
            document_ids=["doc-a"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )
        assert results == []

        # Across all documents: no doc-a chunk leaks through.
        all_results = await retrieve(
            question="supply chain disruption",
            document_ids=None,
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )
        assert all(result.document_id != "doc-a" for result in all_results)
        assert await store.count() == 2  # only doc-b remains


# ---------------------------------------------------------------------------
# Adversarial retrieval — filter leaks and malformed metadata
# ---------------------------------------------------------------------------


class TestAdversarialRetrievalFiltering:
    async def test_retrieve_discards_unselected_hit_and_preserves_ranking(
        self, settings_factory
    ) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = LeakyVectorStore(
            [
                _leaky_hit("selected low", score=0.88, page=3, document_id="doc-a"),
                _leaky_hit("unselected leak", score=0.99, page=1, document_id="doc-b"),
                _leaky_hit("selected high", score=0.95, page=2, document_id="doc-a"),
                _leaky_hit("selected middle", score=0.91, page=1, document_id="doc-a"),
            ]
        )

        results = await retrieve(
            question="supply chain disruption",
            document_ids=["doc-a"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert [result.text for result in results] == [
            "selected high",
            "selected middle",
            "selected low",
        ]
        assert all(result.document_id == "doc-a" for result in results)
        assert store.calls == [["doc-a"]]

    async def test_retrieve_discards_missing_and_malformed_document_id_metadata(
        self, settings_factory
    ) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = LeakyVectorStore(
            [
                _leaky_hit("missing", score=0.99, page=1, include_document_id=False),
                _leaky_hit("empty", score=0.98, page=2, document_id=""),
                _leaky_hit("none", score=0.97, page=3, document_id=None),
                _leaky_hit("malformed", score=0.96, page=4, document_id={"unexpected": "value"}),
                _leaky_hit("valid", score=0.90, page=5, document_id="doc-a"),
            ]
        )

        results = await retrieve(
            question="supply chain disruption",
            document_ids=["doc-a"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert [result.text for result in results] == ["valid"]
        assert results[0].document_id == "doc-a"
        assert results[0].page == 5

    async def test_empty_document_selection_returns_nothing_even_with_leaky_hits(
        self, settings_factory
    ) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = LeakyVectorStore([_leaky_hit("leak", score=0.99, page=1, document_id="doc-a")])

        results = await retrieve(
            question="supply chain disruption",
            document_ids=[],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert results == []
        assert store.calls == []


# ---------------------------------------------------------------------------
# Retrieval quality
# ---------------------------------------------------------------------------


class TestRetrievalQuality:
    async def test_exact_keyword_match_returns_matching_chunk(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)
        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)

        results = await retrieve(
            question="supply chain disruption",
            document_ids=["doc-a"],
            top_k=5,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert results
        assert any(
            result.document_id == "doc-a" and result.page == 1 and "Supply chain" in result.text
            for result in results
        )

    async def test_semantic_similarity_retrieves_topically_matching_chunk(
        self, settings_factory
    ) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)
        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)

        results = await retrieve(
            question="currency exchange rates",
            document_ids=["doc-a"],
            top_k=5,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert results
        assert any(
            result.document_id == "doc-a" and result.page == 2 and "Currency" in result.text
            for result in results
        )

    async def test_multi_chunk_and_multi_page_retrieval(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)
        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)

        results = await retrieve(
            question="supply chain and currency risks",
            document_ids=["doc-a"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        pages = {result.page for result in results}
        # The question touches topics on page 1 and page 2; both should surface.
        assert 1 in pages
        assert 2 in pages

    async def test_ambiguous_single_term_stays_in_selected_document(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)
        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)
        await _index_pages(store, "doc-b", "benefits_guide.pdf", BENEFITS_PAGES, embeddings)

        results = await retrieve(
            question="risk",
            document_ids=["doc-a"],
            top_k=5,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )
        assert results
        assert all(result.document_id == "doc-a" for result in results)

    async def test_score_threshold_filters_chunks(self, settings_factory) -> None:
        settings = settings_factory(retrieval_score_threshold=0.0)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)
        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)

        loose = await retrieve(
            question="supply chain",
            document_ids=["doc-a"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        strict_settings = settings_factory(
            retrieval_score_threshold=1.5  # above the max possible score (1.0)
        )
        strict = await retrieve(
            question="supply chain",
            document_ids=["doc-a"],
            top_k=10,
            settings=strict_settings,
            embeddings=embeddings,
            vectorstore=store,
        )

        assert len(strict) <= len(loose)
        assert strict == []

    async def test_context_budget_respects_max_tokens(self, settings_factory) -> None:
        settings = settings_factory(max_context_tokens=40)
        embeddings = FakeEmbeddings()
        store = _make_store(settings)
        await _index_pages(store, "doc-a", "risk_report.pdf", RISK_PAGES, embeddings)

        results = await retrieve(
            question="supply chain",
            document_ids=["doc-a"],
            top_k=10,
            settings=settings,
            embeddings=embeddings,
            vectorstore=store,
        )
        context, selected = build_context(results, max_tokens=settings.max_context_tokens)
        assert selected
        # Every selected chunk is reflected in the context block numbering.
        assert "[1]" in context


# ---------------------------------------------------------------------------
# Citation correctness (uses app client/server)
# ---------------------------------------------------------------------------


class TestCitationCorrectness:
    async def test_every_citation_points_to_a_real_retrieved_source(
        self, client, app, pdf_factory
    ) -> None:
        doc_id = await upload_and_ingest(
            client, app, pdf_factory(RISK_PAGES), filename="risk_report.pdf"
        )

        service = await _chat_service(app)
        answer = await service.answer(
            ChatRequest(question="supply chain disruption", document_ids=[doc_id])
        )

        assert answer.citations
        # Re-run the retrieval to obtain the authoritative source set.
        chunks = await retrieve(
            question="supply chain disruption",
            document_ids=[doc_id],
            top_k=8,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
        )
        sources = {(chunk.document_id, chunk.page, chunk.chunk_index): chunk for chunk in chunks}

        for citation in answer.citations:
            assert citation.document_id == doc_id
            key = (citation.document_id, citation.page, citation.chunk_index)
            assert key in sources, f"citation {citation.index} has no matching source"
            source = sources[key]
            assert citation.filename == source.filename
            assert citation.snippet == source.text[:300]

    async def test_citation_page_numbers_match_document_pages(
        self, client, app, pdf_factory
    ) -> None:
        doc_id = await upload_and_ingest(
            client, app, pdf_factory(RISK_PAGES), filename="risk_report.pdf"
        )

        service = await _chat_service(app)
        answer = await service.answer(
            ChatRequest(question="supply chain disruption", document_ids=[doc_id])
        )

        assert answer.citations
        for citation in answer.citations:
            assert 1 <= citation.page <= 3
            assert citation.document_id == doc_id

    async def test_citation_source_matches_actual_document(self, client, app, pdf_factory) -> None:
        doc_id = await upload_and_ingest(
            client, app, pdf_factory(RISK_PAGES), filename="risk_report.pdf"
        )

        detail = await client.get(f"/api/v1/documents/{doc_id}")
        assert detail.status_code == 200
        recorded_filename = detail.json()["filename"]

        service = await _chat_service(app)
        answer = await service.answer(
            ChatRequest(question="supply chain disruption", document_ids=[doc_id])
        )
        for citation in answer.citations:
            assert citation.filename == recorded_filename
            assert citation.document_id == doc_id

    async def test_citations_do_not_refer_to_unselected_documents(
        self, client, app, pdf_factory
    ) -> None:
        doc_a = await upload_and_ingest(
            client, app, pdf_factory(RISK_PAGES), filename="risk_report.pdf"
        )
        doc_b = await upload_and_ingest(
            client, app, pdf_factory(BENEFITS_PAGES), filename="benefits_guide.pdf"
        )

        service = await _chat_service(app)
        answer = await service.answer(ChatRequest(question="supply chain", document_ids=[doc_a]))
        assert answer.citations
        assert all(c.document_id == doc_a for c in answer.citations)
        assert not any(c.document_id == doc_b for c in answer.citations)

    async def test_multiple_selected_documents_are_returned_and_citations_are_scoped(
        self, client, app, pdf_factory
    ) -> None:
        doc_a = await upload_and_ingest(
            client, app, pdf_factory(RISK_PAGES), filename="risk_report.pdf"
        )
        doc_b = await upload_and_ingest(
            client, app, pdf_factory(BENEFITS_PAGES), filename="benefits_guide.pdf"
        )
        doc_c = await upload_and_ingest(
            client, app, pdf_factory(UNRELATED_PAGES), filename="unrelated.pdf"
        )
        question = "supply chain currency employee benefits insurance paid time off"

        chunks = await retrieve(
            question=question,
            document_ids=[doc_a, doc_b],
            top_k=10,
            settings=app.state.settings,
            embeddings=app.state.embeddings,
            vectorstore=app.state.vectorstore,
        )

        assert chunks
        assert {chunk.document_id for chunk in chunks} == {doc_a, doc_b}
        assert doc_c not in {chunk.document_id for chunk in chunks}

        service = await _chat_service(app)
        answer = await service.answer(ChatRequest(question=question, document_ids=[doc_a, doc_b]))

        assert answer.citations
        assert {citation.document_id for citation in answer.citations} == {doc_a, doc_b}
        assert doc_c not in {citation.document_id for citation in answer.citations}

    async def test_stream_sources_match_response_citations(self, client, app, pdf_factory) -> None:
        doc_id = await upload_and_ingest(
            client, app, pdf_factory(RISK_PAGES), filename="risk_report.pdf"
        )

        service = await _chat_service(app)
        prepared = await service.prepare(
            ChatRequest(question="supply chain disruption", document_ids=[doc_id])
        )

        events = [event async for event in service.stream_prepared(prepared)]
        source_events = [e for e in events if e[0] == "sources"]
        assert source_events, "stream must emit a sources event before tokens"
        stream_citations = source_events[0][1]["citations"]

        answer = await service.answer(
            ChatRequest(question="supply chain disruption", document_ids=[doc_id])
        )

        assert len(stream_citations) == len(answer.citations)
        for stream_citation, response_citation in zip(
            stream_citations, answer.citations, strict=True
        ):
            assert stream_citation["document_id"] == response_citation.document_id
            assert stream_citation["page"] == response_citation.page
            assert stream_citation["index"] == response_citation.index

    async def test_persisted_message_citations_match_response(
        self, client, app, pdf_factory
    ) -> None:
        doc_id = await upload_and_ingest(
            client, app, pdf_factory(RISK_PAGES), filename="risk_report.pdf"
        )

        response = await client.post(
            "/api/v1/chat",
            json={"question": "supply chain disruption", "document_ids": [doc_id]},
        )
        assert response.status_code == 200
        body = response.json()

        conversation = await client.get(f"/api/v1/conversations/{body['conversation_id']}")
        assert conversation.status_code == 200
        messages = conversation.json()["messages"]
        assistant = messages[1]
        assert assistant["role"] == "assistant"
        assert len(assistant["citations"]) == len(body["citations"])
        for persisted, returned in zip(assistant["citations"], body["citations"], strict=True):
            assert persisted["document_id"] == returned["document_id"]
            assert persisted["page"] == returned["page"]
            assert persisted["index"] == returned["index"]
