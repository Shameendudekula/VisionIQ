"""Storage keys: the only names a storage backend accepts (ADR-0012, point 2).

Keys are built by the server from identifiers it generated, never from anything a client sent:

- originals: ``workspaces/{workspace_id}/media/{media_id}/original.{ext}``;
- derived outputs: ``workspaces/{workspace_id}/analyses/{analysis_id}/{artifact}.{ext}``.

A key that does not match this grammar cannot be constructed, so ``..``, absolute paths,
backslashes, empty segments, upper-case or non-ASCII characters never reach a backend. Prefixes
(for deleting everything under a workspace, a media item or an analysis) follow the same rules.
"""

import re
import uuid
from dataclasses import dataclass
from typing import Final

_UUID: Final = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_EXTENSION: Final = r"[a-z0-9]{1,8}"
_ARTIFACT: Final = r"[a-z0-9][a-z0-9_-]{0,63}"
MEDIA_EXTENSIONS: Final = frozenset({"jpg", "png", "webp", "zip", "mp4", "mov"})

_KEY_PATTERN: Final = re.compile(
    rf"workspaces/{_UUID}/(?:media/{_UUID}/original\.(?:jpg|png|webp|zip|mp4|mov)"
    rf"|analyses/{_UUID}/{_ARTIFACT}\.{_EXTENSION})",
    re.ASCII,
)
_PREFIX_PATTERN: Final = re.compile(
    rf"workspaces/{_UUID}(?:/(?:media|analyses)/{_UUID})?", re.ASCII
)
_MEDIA_KEY_PATTERN: Final = re.compile(
    rf"workspaces/(?P<workspace>{_UUID})/media/(?P<media>{_UUID})/original\.(?:jpg|png|webp|zip|mp4|mov)",
    re.ASCII,
)


class InvalidStorageKeyError(ValueError):
    """A key or prefix outside the grammar. The message never repeats the rejected value."""

    def __init__(self) -> None:
        super().__init__("not a valid storage key")


@dataclass(frozen=True, slots=True)
class StorageKey:
    """A validated object key: ``/``-separated, relative, within the grammar above."""

    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not _KEY_PATTERN.fullmatch(self.value):
            raise InvalidStorageKeyError

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(self.value.split("/"))

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class StoragePrefix:
    """A validated prefix: a workspace, or one media item or analysis inside it."""

    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not _PREFIX_PATTERN.fullmatch(self.value):
            raise InvalidStorageKeyError

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(self.value.split("/"))

    def __str__(self) -> str:
        return self.value


def media_original_key(workspace_id: uuid.UUID, media_id: uuid.UUID, extension: str) -> StorageKey:
    """The key of an uploaded image. ``extension`` comes from the detected format, never from the
    uploaded file name."""
    if extension not in MEDIA_EXTENSIONS:
        raise InvalidStorageKeyError
    return StorageKey(f"workspaces/{workspace_id}/media/{media_id}/original.{extension}")


def workspace_prefix(workspace_id: uuid.UUID) -> StoragePrefix:
    return StoragePrefix(f"workspaces/{workspace_id}")


def media_prefix(workspace_id: uuid.UUID, media_id: uuid.UUID) -> StoragePrefix:
    return StoragePrefix(f"workspaces/{workspace_id}/media/{media_id}")


@dataclass(frozen=True, slots=True)
class MediaKeyIds:
    workspace_id: uuid.UUID
    media_id: uuid.UUID


def parse_media_original_key(key: StorageKey) -> MediaKeyIds | None:
    """The identifiers in an original's key, or ``None`` for any other kind of key."""
    match = _MEDIA_KEY_PATTERN.fullmatch(key.value)
    if match is None:
        return None
    return MediaKeyIds(
        workspace_id=uuid.UUID(match["workspace"]), media_id=uuid.UUID(match["media"])
    )
