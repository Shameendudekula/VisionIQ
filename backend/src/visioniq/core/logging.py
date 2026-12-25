"""Structured logging for the API and workers.

All log records — ours, Uvicorn's, SQLAlchemy's and Celery's — go through one structlog pipeline,
so every line has the same shape (timestamp, level, logger, event, context such as ``request_id``)
and the same redaction rules. Console rendering in development, JSON in production.
"""

import io
import logging
import re
import sys
from collections.abc import Iterator, Mapping
from types import TracebackType
from typing import Any, TextIO

import structlog
from sqlalchemy.exc import StatementError
from structlog.tracebacks import ExceptionDictTransformer
from structlog.types import EventDict, ExcInfo, Processor, WrappedLogger

from visioniq.core.config import Settings

REDACTED = "[REDACTED]"

# A key is sensitive if any of these fragments appears in it (case-insensitive).
_SENSITIVE_KEY_FRAGMENTS = (
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
    "cookie",
    "csrf",
    "api_key",
    "apikey",
    "private_key",
    "credential",
)
_MAX_EXCEPTION_CHAIN = 10
_URL_CREDENTIALS = re.compile(r"(?P<prefix>[a-zA-Z][a-zA-Z0-9+.-]*://[^:@/\s]*):[^@/\s]+@")
_MAX_REDACTION_DEPTH = 5


def _is_sensitive_key(key: str) -> bool:
    normalised = key.lower().replace("-", "_")
    return any(fragment in normalised for fragment in _SENSITIVE_KEY_FRAGMENTS)


def _redact_value(value: Any, depth: int = 0) -> Any:
    if depth > _MAX_REDACTION_DEPTH:
        return value
    if isinstance(value, str):
        return mask_url_credentials(value)
    if isinstance(value, Mapping):
        return {
            k: REDACTED
            if isinstance(k, str) and _is_sensitive_key(k)
            else _redact_value(v, depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return type(value)(_redact_value(v, depth + 1) for v in value)
    return value


def redact_sensitive(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    """Mask sensitive keys and credentials embedded in URLs anywhere in the event."""
    for key, value in list(event_dict.items()):
        if _is_sensitive_key(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = _redact_value(value)
    return event_dict


def mask_url_credentials(text: str) -> str:
    """``scheme://user:password@host`` becomes ``scheme://user:***@host``."""
    return _URL_CREDENTIALS.sub(r"\g<prefix>:***@", text)


def redact_rendered_exception(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    """Mask URL credentials in an exception rendered as data (JSON logs).

    :func:`redact_sensitive` runs before exceptions are rendered, so it never sees an exception's
    message, which can quote a connection URL with its password (Step 0 probe, 2026-11-23)."""
    if "exception" in event_dict:
        event_dict["exception"] = _redact_value(event_dict["exception"])
    return event_dict


def masked_plain_traceback(sio: TextIO, exc_info: ExcInfo) -> None:
    """structlog's plain traceback (console logs), with URL credentials masked. Like the default,
    it never shows local variables."""
    buffer = io.StringIO()
    structlog.dev.plain_traceback(buffer, exc_info)
    sio.write(mask_url_credentials(buffer.getvalue()))


def drop_color_message(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    """Uvicorn attaches an ANSI-coloured duplicate of each message; it is noise in our output."""
    event_dict.pop("color_message", None)
    return event_dict


class SanitizedDatabaseError(Exception):
    """Stands in for a database exception in logs.

    PostgreSQL error messages quote row values (``DETAIL: Key (email)=(alice@example.com) already
    exists``) even when SQLAlchemy hides bound parameters, so only the exception types, SQLSTATE
    and constraint/table/column names are kept.
    """


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < _MAX_EXCEPTION_CHAIN:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_database_error(exc: BaseException) -> bool:
    return isinstance(exc, StatementError) or type(exc).__module__.split(".")[0] == "psycopg"


def _database_error_summary(exc: BaseException) -> str | None:
    chain = list(_exception_chain(exc))
    if not any(_is_database_error(item) for item in chain):
        return None
    parts = [" <- ".join(type(item).__qualname__ for item in chain)]
    for item in chain:
        sqlstate = getattr(item, "sqlstate", None)
        diag = getattr(item, "diag", None)
        if isinstance(sqlstate, str):
            parts.append(f"sqlstate={sqlstate}")
            for field in ("constraint_name", "table_name", "column_name"):
                value = getattr(diag, field, None)
                if isinstance(value, str):
                    parts.append(f"{field}={value}")
            break
    return "; ".join(parts)


def _exc_info_exception(exc_info: object) -> BaseException | None:
    if exc_info is True:
        return sys.exc_info()[1]
    if isinstance(exc_info, BaseException):
        return exc_info
    if (
        isinstance(exc_info, tuple)
        and len(exc_info) == 3
        and isinstance(exc_info[1], BaseException)
    ):
        return exc_info[1]
    return None


def sanitize_database_errors(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    """Replace a logged database exception (anywhere in the chain) with a value-free summary."""
    exc = _exc_info_exception(event_dict.get("exc_info"))
    if exc is None:
        return event_dict
    summary = _database_error_summary(exc)
    if summary is None:
        return event_dict
    traceback: TracebackType | None = exc.__traceback__
    replacement = SanitizedDatabaseError(summary).with_traceback(traceback)
    replacement.__suppress_context__ = True
    event_dict["exc_info"] = (SanitizedDatabaseError, replacement, traceback)
    return event_dict


def configure_logging(settings: Settings) -> None:
    """Configure structlog and route stdlib logging through it. Safe to call more than once."""
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.ExtraAdder(),
        drop_color_message,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        redact_sensitive,
    ]

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Tracebacks never include local variables: a frame's locals can hold passwords or tokens.
    # (structlog's default dict_tracebacks uses show_locals=True.) URL credentials in exception
    # messages are masked after rendering.
    renderer: list[Processor]
    if settings.log_format == "json":
        renderer = [
            structlog.processors.ExceptionRenderer(ExceptionDictTransformer(show_locals=False)),
            redact_rendered_exception,
            structlog.processors.JSONRenderer(),
        ]
    else:
        renderer = [
            structlog.dev.ConsoleRenderer(
                colors=sys.stdout.isatty(), exception_formatter=masked_plain_traceback
            )
        ]

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            sanitize_database_errors,
            *renderer,
        ],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(settings.log_level)

    # Uvicorn installs its own handlers; let records propagate to ours instead.
    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    # Our RequestContextMiddleware writes access logs with request IDs; silence the duplicate.
    logging.getLogger("uvicorn.access").disabled = True
    # SQL echo is controlled by settings.database_echo, not the root level.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.stdlib.get_logger(name)
    return logger
