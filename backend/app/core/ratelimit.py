from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque

from fastapi import Request

from app.core.config import Settings
from app.core.errors import RateLimitedError


def client_ip(request: Request, settings: Settings | None = None) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded and settings and settings.trusted_proxy_ips:
        # Only trust X-Forwarded-For if the direct connection comes from a trusted proxy.
        # Check if the request.client.host (direct connection IP) is a trusted proxy.
        client_host = request.client.host if request.client else "unknown"
        if client_host in settings.trusted_proxy_ips:
            # Request came from a trusted proxy; use the first IP in X-Forwarded-For
            # as the original client IP (last untrusted hop).
            return forwarded.split(",")[0].strip()
    # For direct clients or untrusted proxies, use the direct connection host
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """In-memory sliding-window limiter.

    Deliberately process-local: it protects a single instance from accidental
    abuse. Multi-replica deployments should move this to Redis.
    """

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def hit(self, bucket: str, key: str, *, limit: int, window_seconds: float) -> None:
        now = time.monotonic()
        async with self._lock:
            if len(self._hits) > 4096:
                self._prune(now, window_seconds)
            entries = self._hits[(bucket, key)]
            cutoff = now - window_seconds
            while entries and entries[0] < cutoff:
                entries.popleft()
            if len(entries) >= limit:
                retry_after = max(1, int(window_seconds - (now - entries[0])) + 1)
                raise RateLimitedError(
                    "Too many requests. Try again shortly.",
                    extra={"retry_after": retry_after},
                )
            entries.append(now)

    def _prune(self, now: float, window_seconds: float) -> None:
        cutoff = now - window_seconds
        for key, entries in list(self._hits.items()):
            while entries and entries[0] < cutoff:
                entries.popleft()
            if not entries:
                del self._hits[key]

    def reset(self) -> None:
        self._hits.clear()


def _limiter(request: Request) -> RateLimiter:
    return request.app.state.rate_limiter


async def enforce_chat_rate_limit(request: Request) -> None:
    settings: Settings = request.app.state.settings
    if not settings.rate_limit_enabled:
        return
    await _limiter(request).hit(
        "chat",
        client_ip(request, settings),
        limit=settings.chat_rate_limit_per_minute,
        window_seconds=60,
    )


async def enforce_upload_rate_limit(request: Request) -> None:
    settings: Settings = request.app.state.settings
    if not settings.rate_limit_enabled:
        return
    await _limiter(request).hit(
        "upload",
        client_ip(request, settings),
        limit=settings.upload_rate_limit_per_hour,
        window_seconds=3600,
    )
