from __future__ import annotations

from collections.abc import AsyncIterator

from httpx import ASGITransport, AsyncClient
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.types import ASGIApp

from app.core.middleware import SECURITY_HEADERS, SecurityHeadersMiddleware


async def _get(inner: ASGIApp) -> tuple[int, dict[str, str], str]:
    application = SecurityHeadersMiddleware(inner)
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.get("/")
    return response.status_code, dict(response.headers), response.text


def _assert_headers(headers: dict[str, str]) -> None:
    for name, value in SECURITY_HEADERS.items():
        assert headers[name] == value


def test_expected_header_set() -> None:
    assert SECURITY_HEADERS == {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "strict-origin-when-cross-origin",
    }


async def test_headers_on_success_response() -> None:
    status, headers, _ = await _get(JSONResponse({"ok": True}))
    assert status == 200
    _assert_headers(headers)


async def test_headers_on_202_response() -> None:
    status, headers, _ = await _get(Response(status_code=202))
    assert status == 202
    _assert_headers(headers)


async def test_headers_on_204_response() -> None:
    status, headers, _ = await _get(Response(status_code=204))
    assert status == 204
    _assert_headers(headers)


async def test_headers_on_error_response() -> None:
    status, headers, _ = await _get(JSONResponse({"detail": "broken"}, status_code=500))
    assert status == 500
    _assert_headers(headers)


async def test_headers_on_streaming_response() -> None:
    async def chunks() -> AsyncIterator[str]:
        yield "event: token\n\n"
        yield "data: {}\n\n"

    status, headers, body = await _get(StreamingResponse(chunks(), media_type="text/event-stream"))
    assert status == 200
    assert body == "event: token\n\ndata: {}\n\n"
    _assert_headers(headers)


async def test_existing_header_value_is_preserved() -> None:
    _, headers, _ = await _get(
        JSONResponse({"ok": True}, headers={"x-frame-options": "SAMEORIGIN"})
    )
    assert headers["x-frame-options"] == "SAMEORIGIN"
    assert headers["x-content-type-options"] == "nosniff"
