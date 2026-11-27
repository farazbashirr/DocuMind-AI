from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from app.core.errors import IngestionError, PdfEncryptedError, PdfNoTextError

_NULLS = re.compile(r"\x00")
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = _NULLS.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


@dataclass(frozen=True)
class ExtractedPdf:
    pages: list[str]
    page_count: int
    title: str | None
    text_page_count: int


def extract_pdf(path: Path, *, max_pages: int) -> ExtractedPdf:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # pypdf raises several unrelated exception types
        raise IngestionError("The file could not be parsed as a PDF.") from exc

    if reader.is_encrypted:
        try:
            unlocked = bool(reader.decrypt(""))
        except Exception:
            unlocked = False
        if not unlocked:
            raise PdfEncryptedError("Password-protected PDFs are not supported.")

    if len(reader.pages) > max_pages:
        raise IngestionError(f"PDF has {len(reader.pages)} pages; the limit is {max_pages}.")

    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(clean_text(page.extract_text() or ""))
        except Exception:
            pages.append("")

    text_pages = sum(1 for text in pages if len(text) >= 20)
    if text_pages == 0:
        raise PdfNoTextError(
            "No extractable text was found. Scanned PDFs require OCR, which is not supported yet."
        )

    title = None
    try:
        title = reader.metadata.title if reader.metadata else None
    except Exception:
        title = None

    return ExtractedPdf(
        pages=pages,
        page_count=len(pages),
        title=title,
        text_page_count=text_pages,
    )
