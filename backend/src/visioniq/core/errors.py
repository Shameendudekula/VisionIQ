"""Consistent error responses.

Every non-2xx response uses one envelope::

    {"error": {"code": "...", "message": "...", "request_id": "...", "details": [...] | null}}

Unhandled exceptions are converted to a generic 500 by
:class:`visioniq.core.request_context.RequestContextMiddleware`, so internal details never leave
the server.
"""

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from starlette.exceptions import HTTPException as StarletteHTTPException

from visioniq.core.logging import get_logger

logger = get_logger(__name__)

INTERNAL_ERROR_MESSAGE = "An unexpected error occurred."

_CODES_BY_STATUS: dict[int, str] = {
    400: "bad_request",
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    503: "service_unavailable",
}


class ErrorDetail(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class AppError(Exception):
    """Base class for errors that are safe to show to API clients."""

    status_code: int = 500
    code: str = "internal_error"
    message: str = INTERNAL_ERROR_MESSAGE

    def __init__(self, message: str | None = None, *, headers: dict[str, str] | None = None):
        self.message = message or self.message
        self.headers = headers
        super().__init__(self.message)


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"
    message = "The requested resource was not found."


class ConflictError(AppError):
    status_code = 409
    code = "conflict"
    message = "The request conflicts with the current state of the resource."


class CsrfError(AppError):
    """A state-changing request failed the Origin or CSRF-token check. Never says which."""

    status_code = 403
    code = "csrf_failed"
    message = "The request could not be verified. Refresh the page and try again."


class ServiceUnavailableError(AppError):
    """A dependency or capacity limit prevents serving the request. Never says which."""

    status_code = 503
    code = "service_unavailable"
    message = "The service is temporarily unavailable. Please try again later."


def retry_after_seconds(wait_ms: int) -> int:
    """HTTP ``Retry-After`` (whole seconds) for a wait in milliseconds, rounded up so a client
    that waits exactly this long is never early. A blocked request always has a positive wait."""
    if wait_ms <= 0:
        raise ValueError("a blocked request must have a positive wait")
    return -(-wait_ms // 1000)


class RateLimitedError(AppError):
    """Too many attempts. The message never reveals which limit was reached."""

    status_code = 429
    code = "rate_limited"
    message = "Too many attempts. Please try again later."

    def __init__(self, retry_after_ms: int) -> None:
        self.retry_after_ms = retry_after_ms
        self.retry_after_s = retry_after_seconds(retry_after_ms)
        super().__init__(headers={"Retry-After": str(self.retry_after_s)})


class DeploymentLimitError(RateLimitedError):
    """A deployment-wide limit (all addresses and clients together) is used up. Says nothing
    about any one address or client."""

    code = "deployment_limit_reached"
    message = (
        "This deployment has reached its limit for account emails for now. Please try again later."
    )


class ModelUnavailableError(AppError):
    """The model's checkpoint (or derived data) is not installed or failed verification here."""

    status_code = 409
    code = "model_unavailable"
    message = "Checkpoint missing or invalid. Check Model Lab."


class StorageUnavailableError(ServiceUnavailableError):
    """The media store failed (the file was not stored, read or deleted)."""

    code = "storage_unavailable"
    message = (
        "File storage is unavailable right now, so nothing was changed. Please try again later."
    )


def code_for_status(status_code: int) -> str:
    if status_code in _CODES_BY_STATUS:
        return _CODES_BY_STATUS[status_code]
    return "internal_error" if status_code >= 500 else "http_error"


def request_id_from_scope_state(state: dict[str, Any] | None) -> str | None:
    if not state:
        return None
    value = state.get("request_id")
    return value if isinstance(value, str) else None


def error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str | None,
    details: list[ErrorDetail] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, request_id=request_id, details=details)
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers=headers,
    )


def _request_id(request: Request) -> str | None:
    return request_id_from_scope_state(request.scope.get("state"))


# Starlette types handlers as (Request, Exception); each is registered for one subclass only.
async def _app_error_handler(request: Request, raw_exc: Exception) -> JSONResponse:
    exc = cast(AppError, raw_exc)
    if exc.status_code >= 500:
        # 503s are expected conditions (dependency down, capacity reached) that the raising
        # component has already logged; a traceback adds noise and could carry a chained cause.
        logger.error(
            "app_error",
            code=exc.code,
            status_code=exc.status_code,
            exc_info=exc if exc.status_code == 500 else None,
        )
    return error_response(
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
        request_id=_request_id(request),
        headers=exc.headers,
    )


async def _http_exception_handler(request: Request, raw_exc: Exception) -> JSONResponse:
    exc = cast(StarletteHTTPException, raw_exc)
    # Starlette types `detail` as str, but FastAPI's HTTPException accepts any JSON value.
    detail: object = exc.detail
    if exc.status_code >= 500:
        message = INTERNAL_ERROR_MESSAGE
    elif isinstance(detail, str):
        message = detail
    else:
        message = HTTPStatus(exc.status_code).phrase
    return error_response(
        status_code=exc.status_code,
        code=code_for_status(exc.status_code),
        message=message,
        request_id=_request_id(request),
        headers=exc.headers,
    )


async def _validation_exception_handler(request: Request, raw_exc: Exception) -> JSONResponse:
    exc = cast(RequestValidationError, raw_exc)
    # Deliberately drop "input" and "ctx": the rejected value may be a password or other secret.
    details = [
        ErrorDetail(
            loc=list(err.get("loc", ())), msg=str(err.get("msg", "")), type=str(err.get("type", ""))
        )
        for err in exc.errors()
    ]
    return error_response(
        status_code=422,
        code="validation_error",
        message="Request validation failed.",
        request_id=_request_id(request),
        details=details,
    )


async def _database_unavailable_handler(request: Request, raw_exc: Exception) -> JSONResponse:
    """The database could not be reached or used (connection refused or lost, pool exhausted,
    lock or statement timeout): a temporary condition, so 503 rather than 500. Only the error
    type is logged; messages can name hosts, and values are hidden by ``hide_parameters``."""
    original = getattr(raw_exc, "orig", None)
    logger.error(
        "database_unavailable",
        error_type=type(original or raw_exc).__name__,
        method=request.method,
        path=request.url.path,
    )
    error = ServiceUnavailableError()
    return error_response(
        status_code=error.status_code,
        code=error.code,
        message=error.message,
        request_id=_request_id(request),
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(OperationalError, _database_unavailable_handler)
    app.add_exception_handler(PoolTimeoutError, _database_unavailable_handler)
    app.add_exception_handler(AppError, _app_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
