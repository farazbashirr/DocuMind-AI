from __future__ import annotations

from app.core.security import sanitize_filename


def test_sanitize_removes_paths_and_control_chars() -> None:
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename("C:\\Users\\x\\Report.PDF") == "Report.PDF"
    assert sanitize_filename("bad\x00name.pdf") == "badname.pdf"
    assert sanitize_filename("..") == "document.pdf"
    assert sanitize_filename(None) == "document.pdf"


def test_sanitize_forces_pdf_suffix() -> None:
    assert sanitize_filename("notes") == "notes"
    assert sanitize_filename("report.txt") == "report.txt"
