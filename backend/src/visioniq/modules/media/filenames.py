"""The uploaded file's name: read from ``Content-Disposition`` and kept for display only.

The body of an upload is the raw image, so the name travels in a header (RFC 6266), never in the
URL (query strings end up in proxy logs)::

    Content-Disposition: attachment; filename*=UTF-8''holiday%20photo.jpg
    Content-Disposition: attachment; filename="photo.jpg"

``filename*`` (UTF-8, percent-encoded) takes precedence over ``filename``. The name never becomes
part of a storage key or path (ADR-0012, point 2): it is reduced to its last path segment, and
control, formatting (bidirectional overrides, zero-width characters), private-use and unassigned
characters are removed, so it displays as what it is.
"""

import re
import unicodedata
from typing import Final
from urllib.parse import unquote_to_bytes

DISPLAY_NAME_MAX_LENGTH: Final = 255
HEADER_MAX_LENGTH: Final = 2048
# RFC 9110 "token" characters (tchar), as used in header parameter names and values.
_TCHARS: Final = r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_QUOTED: Final = r'"(?:[^"\\\x00-\x1f\x7f]|\\[\x20-\x7e])*"'
_PARAMETER: Final = re.compile(rf"\s*;\s*({_TCHARS})\s*=\s*({_TCHARS}|{_QUOTED})\s*", re.ASCII)
_TYPE: Final = re.compile(rf"\s*({_TCHARS})\s*", re.ASCII)
_EXTENDED_VALUE: Final = re.compile(
    r"(?i:utf-8)'[A-Za-z0-9-]*'((?:%[0-9A-Fa-f]{2}|[!#$&+.^_`|~0-9A-Za-z-])*)"
)
_REMOVED_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
_WHITESPACE: Final = re.compile(r"\s+")


class FileNameError(ValueError):
    """The header could not be parsed. The message never repeats it."""

    def __init__(self) -> None:
        super().__init__("Content-Disposition could not be parsed")


def file_name_from_header(value: str | None) -> str | None:
    """The file name a ``Content-Disposition`` header carries, or ``None`` without one."""
    if value is None:
        return None
    if len(value) > HEADER_MAX_LENGTH:
        raise FileNameError
    match = _TYPE.match(value)
    if match is None:
        raise FileNameError
    parameters: dict[str, str] = {}
    position = match.end()
    while position < len(value):
        parameter = _PARAMETER.match(value, position)
        if parameter is None:
            raise FileNameError
        name = parameter[1].lower()
        if name in parameters:
            raise FileNameError
        parameters[name] = parameter[2]
        position = parameter.end()
    if "filename*" in parameters:
        return _decode_extended(parameters["filename*"])
    if "filename" in parameters:
        raw = parameters["filename"]
        if raw.startswith('"'):
            return re.sub(r"\\(.)", r"\1", raw[1:-1])
        return raw
    return None


def _decode_extended(value: str) -> str:
    match = _EXTENDED_VALUE.fullmatch(value)
    if match is None:
        raise FileNameError
    try:
        return unquote_to_bytes(match[1]).decode("utf-8")
    except UnicodeDecodeError:
        raise FileNameError from None


def display_name(file_name: str | None, *, fallback: str) -> str:
    """A name that is safe to show: last path segment only, invisible and control characters
    removed, whitespace collapsed, at most 255 characters. ``fallback`` when nothing is left."""
    if file_name is None:
        return fallback
    text = unicodedata.normalize("NFC", file_name)
    text = re.split(r"[/\\]", text)[-1]
    text = "".join(
        character
        for character in text
        if unicodedata.category(character) not in _REMOVED_CATEGORIES
    )
    text = _WHITESPACE.sub(" ", text).strip()
    text = text[:DISPLAY_NAME_MAX_LENGTH].strip()
    if not text or set(text) <= {"."}:
        return fallback
    return text
