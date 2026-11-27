from __future__ import annotations

import re
import secrets
from pathlib import PurePath

from fastapi import Request

from app.core.config import Settings
from app.core.errors import UnauthorizedError

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._ ()\-\[\]]+")


def sanitize_filename(raw: str | None, *, fallback: str = "document.pdf") -> str:
    """Keeps a display-only filename. Storage always uses a generated UUID."""
    name = PurePath((raw or "").replace("\\", "/")).name
    name = _CONTROL_CHARS.sub("", name).strip()
    name = _UNSAFE_NAME_CHARS.sub("_", name)
    name = name.lstrip(".") or fallback
    return name[:180]


def require_api_key(request: Request) -> None:
    settings: Settings = request.app.state.settings
    if settings.api_key is None:
        return
    provided = request.headers.get("x-api-key", "")
    if not secrets.compare_digest(provided, settings.api_key.get_secret_value()):
        raise UnauthorizedError("A valid X-API-Key header is required.")


def looks_like_pdf(header: bytes) -> bool:
    return header.startswith(b"%PDF-")
