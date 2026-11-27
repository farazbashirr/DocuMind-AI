from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from app.core.errors import PdfEncryptedError, PdfNoTextError
from app.services.pdf import extract_pdf


def test_extracts_pages(pdf_factory, tmp_path) -> None:
    path = tmp_path / "sample.pdf"
    path.write_bytes(
        pdf_factory(
            [
                "The first page discusses quarterly revenue growth.",
                "The second page covers supply chain risk in detail.",
            ]
        )
    )
    result = extract_pdf(path, max_pages=10)
    assert result.page_count == 2
    assert result.text_page_count == 2
    assert "revenue" in result.pages[0]
    assert "supply chain" in result.pages[1]


def test_rejects_encrypted_pdf(tmp_path) -> None:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    writer.write(buffer)
    path = tmp_path / "locked.pdf"
    path.write_bytes(buffer.getvalue())

    with pytest.raises(PdfEncryptedError):
        extract_pdf(path, max_pages=10)


def test_rejects_pdf_without_text(tmp_path) -> None:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    path = tmp_path / "blank.pdf"
    path.write_bytes(buffer.getvalue())

    with pytest.raises(PdfNoTextError):
        extract_pdf(path, max_pages=10)


def test_rejects_too_many_pages(pdf_factory, tmp_path) -> None:
    path = tmp_path / "long.pdf"
    path.write_bytes(pdf_factory(["Page one text is here.", "Page two text is here."]))

    with pytest.raises(Exception) as excinfo:
        extract_pdf(path, max_pages=1)
    assert "limit" in str(excinfo.value)
