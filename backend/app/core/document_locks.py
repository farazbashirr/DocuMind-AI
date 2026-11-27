from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class DocumentLocks:
    """In-process, per-document mutual exclusion for external side effects.

    ChromaDB and local storage cannot participate in the SQLite transaction that
    coordinates document state. Callers hold one of these locks while mutating
    either store so a delete cannot be accepted midway through ingestion.
    """

    def __init__(self) -> None:
        self._guard = asyncio.Lock()
        self._locks: dict[str, asyncio.Lock] = {}
        self._holders: dict[str, int] = {}

    @asynccontextmanager
    async def hold(self, document_id: str) -> AsyncIterator[None]:
        async with self._guard:
            lock = self._locks.setdefault(document_id, asyncio.Lock())
            self._holders[document_id] = self._holders.get(document_id, 0) + 1
        try:
            async with lock:
                yield
        finally:
            async with self._guard:
                remaining = self._holders[document_id] - 1
                if remaining <= 0:
                    self._holders.pop(document_id, None)
                    self._locks.pop(document_id, None)
                else:
                    self._holders[document_id] = remaining
