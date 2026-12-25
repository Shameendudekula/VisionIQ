"""Streaming stored objects to clients, with single-range ``Range`` support (video seeking).

Responses carry ``X-Content-Type-Options: nosniff``, a fixed ``Content-Type`` from the database
(never from the file name), ``Content-Disposition`` with a server-built ASCII file name, and
``Cache-Control: private`` so shared caches never keep a user's media.
"""

import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import BinaryIO, Final, Literal

from fastapi.responses import Response, StreamingResponse

CHUNK_BYTES: Final = 1 << 16
_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


@dataclass(frozen=True, slots=True)
class StoredFile:
    open: Callable[[], AbstractContextManager[BinaryIO]]
    size: int
    content_type: str
    file_name: str


def parse_range(header: str | None, size: int) -> tuple[int, int] | Literal["invalid"] | None:
    """``(start, end)`` inclusive for one satisfiable range; ``None`` for no (or an ignored,
    multi-part) range; ``"invalid"`` for an unsatisfiable one (416)."""
    if not header:
        return None
    match = _RANGE.match(header.strip())
    if match is None:
        return None  # multi-range or another unit: serve the whole file (RFC 9110 allows it)
    first, last = match.groups()
    if size <= 0 or max(len(first), len(last)) > 20 or (not first and not last):
        return "invalid"
    if not first:  # suffix range: the last N bytes
        length = int(last)
        if length == 0:
            return "invalid"
        return max(0, size - length), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size or end < start:
        return "invalid"
    return start, min(end, size - 1)


def _chunks(stored: StoredFile, start: int, end: int) -> Iterator[bytes]:
    with stored.open() as handle:
        handle.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = handle.read(min(CHUNK_BYTES, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def file_response(
    stored: StoredFile,
    range_header: str | None,
    *,
    disposition: Literal["inline", "attachment"] = "inline",
) -> Response:
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
        "Content-Disposition": f'{disposition}; filename="{stored.file_name}"',
    }
    if stored.size == 0:
        return Response(b"", media_type=stored.content_type, headers=headers)
    wanted = parse_range(range_header, stored.size)
    if wanted == "invalid":
        return Response(
            status_code=416, headers={**headers, "Content-Range": f"bytes */{stored.size}"}
        )
    start, end = wanted if wanted is not None else (0, stored.size - 1)
    headers["Content-Length"] = str(end - start + 1)
    status = 200
    if wanted is not None:
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{stored.size}"
    return StreamingResponse(
        _chunks(stored, start, end),
        status_code=status,
        media_type=stored.content_type,
        headers=headers,
    )
