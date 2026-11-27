from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import request_id_var

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Domain error that maps to a stable HTTP problem response."""

    code: str = "internal_error"
    status_code: int = 500
    title: str = "Internal server error"

    def __init__(
        self,
        detail: str | None = None,
        *,
        status_code: int | None = None,
        code: str | None = None,
        title: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.detail = detail or self.title
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        if title is not None:
            self.title = title
        self.extra = extra or {}
        super().__init__(self.detail)


class ValidationAppError(AppError):
    code = "validation_error"
    status_code = 422
    title = "Validation error"


class NotFoundError(AppError):
    code = "not_found"
    status_code = 404
    title = "Not found"


class ConflictError(AppError):
    code = "conflict"
    status_code = 409
    title = "Conflict"


class PayloadTooLargeError(AppError):
    code = "file_too_large"
    status_code = 413
    title = "File too large"


class UnsupportedMediaTypeError(AppError):
    code = "invalid_file_type"
    status_code = 415
    title = "Unsupported file type"


class UnauthorizedError(AppError):
    code = "unauthorized"
    status_code = 401
    title = "Unauthorized"


class RateLimitedError(AppError):
    code = "rate_limited"
    status_code = 429
    title = "Too many requests"


class ServiceUnavailableError(AppError):
    code = "service_unavailable"
    status_code = 503
    title = "Service unavailable"


class ConfigurationError(AppError):
    code = "configuration_error"
    status_code = 503
    title = "Service not configured"


class LLMError(AppError):
    code = "llm_unavailable"
    status_code = 503
    title = "Language model unavailable"


class IngestionError(AppError):
    code = "ingestion_failed"
    status_code = 422
    title = "Document ingestion failed"


class PdfEncryptedError(IngestionError):
    code = "pdf_encrypted"
    title = "Encrypted PDF"


class PdfNoTextError(IngestionError):
    code = "pdf_no_text"
    title = "No extractable text"


def problem_payload(
    *,
    status: int,
    code: str,
    title: str,
    detail: str,
    request_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": f"https://documind.local/errors/{code.replace('_', '-')}",
        "title": title,
        "status": status,
        "code": code,
        "detail": detail,
        "request_id": request_id or request_id_var.get(),
    }
    if extra:
        payload.update(extra)
    return payload


def problem_response(
    *,
    status: int,
    code: str,
    title: str,
    detail: str,
    request_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=problem_payload(
            status=status,
            code=code,
            title=title,
            detail=detail,
            request_id=request_id,
            extra=extra,
        ),
        media_type="application/problem+json",
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error(
                "application error",
                extra={"error_code": exc.code},
                exc_info=exc,
            )
        else:
            logger.info("client error", extra={"error_code": exc.code})
        return problem_response(
            status=exc.status_code,
            code=exc.code,
            title=exc.title,
            detail=exc.detail,
            extra=exc.extra,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(part) for part in err.get("loc", [])),
                "message": err.get("msg", "invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return problem_response(
            status=422,
            code="validation_error",
            title="Validation error",
            detail="The request body or parameters are invalid.",
            extra={"errors": errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return problem_response(
            status=exc.status_code,
            code=code,
            title=detail,
            detail=detail,
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled exception", extra={"error_code": "internal_error"})
        return problem_response(
            status=500,
            code="internal_error",
            title="Internal server error",
            detail="An unexpected error occurred. Quote the request ID when reporting it.",
        )
