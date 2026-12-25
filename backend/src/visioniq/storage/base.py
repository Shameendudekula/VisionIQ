"""The storage interface (ADR-0012, point 1) and its errors.

Operations are synchronous and blocking: callers run them in a worker thread
(``asyncio.to_thread`` or the media executor), never on the event loop. A future S3-compatible
backend implements the same protocol.

Errors never carry filesystem paths or other internal details, so they are safe to log; the API
turns them into generic responses.
"""

from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import BinaryIO, Protocol

from visioniq.storage.keys import StorageKey, StoragePrefix


@dataclass(frozen=True, slots=True)
class ObjectInfo:
    size_bytes: int
    modified_at: datetime


class StorageError(Exception):
    """A storage operation failed. ``reason`` is a short code (for example ``EACCES``); the
    message never contains a path."""

    def __init__(self, operation: str, reason: str) -> None:
        self.operation = operation
        self.reason = reason
        super().__init__(f"storage {operation} failed: {reason}")


class ObjectNotFoundError(StorageError):
    def __init__(self, operation: str) -> None:
        super().__init__(operation, "not_found")


class ObjectExistsError(StorageError):
    """Objects are written once: a key that already exists is never overwritten."""

    def __init__(self) -> None:
        super().__init__("write", "exists")


class ObjectTooLargeError(StorageError):
    def __init__(self) -> None:
        super().__init__("write", "too_large")


class InsufficientStorageError(StorageError):
    """The volume is nearly full: new objects are refused before anything is written."""

    def __init__(self) -> None:
        super().__init__("capacity", "insufficient_space")


class StorageBackend(Protocol):
    def ensure_capacity(self, incoming_bytes: int) -> None:
        """Raise :class:`InsufficientStorageError` if storing ``incoming_bytes`` more would leave
        less free space than the backend's minimum."""

    def write(self, key: StorageKey, chunks: Iterable[bytes], *, max_bytes: int) -> int:
        """Store a new object atomically and return its size. No partial object is ever
        visible; an existing key is never overwritten (:class:`ObjectExistsError`)."""

    def open(self, key: StorageKey) -> AbstractContextManager[BinaryIO]:
        """Open an object for streamed reading (:class:`ObjectNotFoundError` if missing)."""

    def stat(self, key: StorageKey) -> ObjectInfo | None:
        """Size and modification time, or ``None`` if the object does not exist."""

    def delete(self, key: StorageKey) -> bool:
        """Delete one object; ``False`` if it did not exist."""

    def delete_prefix(self, prefix: StoragePrefix) -> bool:
        """Delete every object under ``prefix``; ``False`` if there was nothing."""

    def iter_objects(
        self, prefix: StoragePrefix | None = None
    ) -> Iterator[tuple[StorageKey, ObjectInfo]]:
        """Every stored object (under ``prefix``), for clean-up tasks. Entries that are not valid
        keys are skipped, never followed."""

    def remove_stale_temporary_files(self, older_than: timedelta) -> int:
        """Remove temporary files left by interrupted writes; returns how many were removed."""
