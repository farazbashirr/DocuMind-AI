from __future__ import annotations

from app.services.chunking import chunk_pages


def test_chunks_keep_page_numbers_and_limits(settings_factory) -> None:
    settings = settings_factory(chunk_size_tokens=40, chunk_overlap_tokens=8, min_chunk_tokens=5)
    pages = [
        "Alpha beta gamma delta epsilon zeta eta theta. " * 6,
        "",
        "Supply chain disruption and currency volatility remain the largest risks. " * 4,
    ]
    chunks = chunk_pages(pages, settings)

    assert chunks
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert {chunk.page for chunk in chunks} == {1, 3}
    assert all(chunk.token_count <= 48 for chunk in chunks)
    assert any("Supply chain" in chunk.text for chunk in chunks)


def test_drops_tiny_chunks(settings_factory) -> None:
    settings = settings_factory(min_chunk_tokens=50, chunk_size_tokens=100)
    chunks = chunk_pages(["short header"], settings)
    assert chunks == []


def test_respects_max_chunks(settings_factory) -> None:
    settings = settings_factory(
        chunk_size_tokens=20,
        chunk_overlap_tokens=4,
        min_chunk_tokens=1,
        max_chunks_per_document=3,
    )
    chunks = chunk_pages(["word " * 200], settings)
    assert len(chunks) == 3
