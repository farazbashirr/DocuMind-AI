from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi import UploadFile

from app.core.errors import PayloadTooLargeError

_CHUNK = 1024 * 1024


class LocalStorage:
    """Local-disk storage. Kept deliberately small so S3 can replace it later."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, relative: str) -> Path:
        resolved = (self.root / relative).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError("storage path escapes the storage root")
        return resolved

    async def save_upload(
        self, upload: UploadFile, stored_name: str, *, max_bytes: int
    ) -> tuple[int, str]:
        destination = self.path(stored_name)
        partial = destination.with_suffix(destination.suffix + ".part")
        digest = hashlib.sha256()
        size = 0
        try:
            with partial.open("wb") as handle:
                while chunk := await upload.read(_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        raise PayloadTooLargeError(
                            f"PDF exceeds the {max_bytes // (1024 * 1024)} MB limit."
                        )
                    digest.update(chunk)
                    handle.write(chunk)
            if size == 0:
                raise ValueError("uploaded file is empty")
            partial.replace(destination)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return size, digest.hexdigest()

    def delete(self, relative: str) -> None:
        try:
            self.path(relative).unlink(missing_ok=True)
        except ValueError:
            return
