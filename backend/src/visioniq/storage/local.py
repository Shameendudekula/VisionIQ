"""Local filesystem storage, rooted at ``VISIONIQ_MEDIA_ROOT`` (ADR-0012, points 1-3).

**No symbolic link below the root is ever followed.** Every operation walks from the root one
directory at a time with ``O_NOFOLLOW`` and directory file descriptors (``openat``, ``mkdirat``,
``linkat``, ``unlinkat``), so a link planted inside the root makes the operation fail instead of
redirecting it elsewhere. Together with the key grammar (:mod:`visioniq.storage.keys`) nothing can
be read, written or deleted outside the root. The root itself comes from configuration and is
trusted.

**Writes are atomic and private.** Data streams into a temporary file in ``<root>/.tmp`` (same
filesystem) with the size limit enforced as bytes arrive. The file is flushed to disk, then
hard-linked to its key (``linkat`` fails if the key exists, so nothing is ever overwritten), and
the temporary name is removed. The directory is flushed too, so the new entry survives a crash.
A partial object is never visible under a key. Files are created ``0600``, directories ``0700``.

**Filesystems without hard links** (Azure Files over SMB, where ``linkat`` fails with
``ENOTSUP``): the key is claimed with an exclusive create (so an existing key still fails and
nothing is overwritten), then the complete temporary file is renamed over the claim, so the object
still appears whole. A crash between the two leaves an empty file under a key that no row points
to yet; the orphan clean-up removes it (:mod:`visioniq.modules.media.cleanup`).

Errors carry an ``errno`` code, never a path.
"""

import errno
import os
import secrets
import shutil
import stat
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Final

from visioniq.storage.base import (
    InsufficientStorageError,
    ObjectExistsError,
    ObjectInfo,
    ObjectNotFoundError,
    ObjectTooLargeError,
    StorageError,
)
from visioniq.storage.keys import InvalidStorageKeyError, StorageKey, StoragePrefix

TEMP_DIRECTORY: Final = ".tmp"
TEMP_SUFFIX: Final = ".part"
FILE_MODE: Final = 0o600
DIRECTORY_MODE: Final = 0o700

_ROOT_FLAGS: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
_DIRECTORY_FLAGS: Final = _ROOT_FLAGS | os.O_NOFOLLOW
_NEW_FILE_FLAGS: Final = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
# O_NONBLOCK: opening a FIFO planted under a key must not block; regular files ignore the flag.
_READ_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
# linkat on a filesystem without hard links (Azure Files over SMB).
_NO_HARD_LINKS: Final = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP})


def _reason(exc: OSError) -> str:
    """A path-free description of an OS error: its ``errno`` name."""
    return errno.errorcode.get(exc.errno, "EIO") if exc.errno else type(exc).__name__


def _raise(error: OSError) -> None:
    raise error


def _info(st: os.stat_result) -> ObjectInfo:
    return ObjectInfo(
        size_bytes=st.st_size, modified_at=datetime.fromtimestamp(st.st_mtime, tz=UTC)
    )


class LocalStorage:
    """:class:`~visioniq.storage.base.StorageBackend` on a local directory."""

    def __init__(self, root: Path, *, min_free_bytes: int) -> None:
        self._root = root
        self._min_free_bytes = min_free_bytes

    # ── capacity ──────────────────────────────────────────────

    def ensure_capacity(self, incoming_bytes: int) -> None:
        try:
            free = shutil.disk_usage(self._root).free
        except OSError as exc:
            raise StorageError("capacity", _reason(exc)) from None
        if free - incoming_bytes < self._min_free_bytes:
            raise InsufficientStorageError

    # ── objects ───────────────────────────────────────────────

    def write(self, key: StorageKey, chunks: Iterable[bytes], *, max_bytes: int) -> int:
        parts = key.parts
        temporary = f"{secrets.token_hex(16)}{TEMP_SUFFIX}"
        try:
            temp_fd = self._open_directory((TEMP_DIRECTORY,), create=True)
        except OSError as exc:
            raise StorageError("write", _reason(exc)) from None
        try:
            size = self._write_temporary(temp_fd, temporary, chunks, max_bytes)
            directory_fd = self._open_directory(parts[:-1], create=True)
            try:
                try:
                    os.link(
                        temporary,
                        parts[-1],
                        src_dir_fd=temp_fd,
                        dst_dir_fd=directory_fd,
                        follow_symlinks=False,
                    )
                except OSError as exc:
                    if exc.errno not in _NO_HARD_LINKS:
                        raise
                    self._claim_and_rename(temp_fd, temporary, directory_fd, parts[-1])
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except FileExistsError:
            raise ObjectExistsError from None
        except OSError as exc:
            raise StorageError("write", _reason(exc)) from None
        finally:
            with suppress(OSError):
                os.unlink(temporary, dir_fd=temp_fd)
            os.close(temp_fd)
        return size

    @contextmanager
    def open(self, key: StorageKey) -> Iterator[BinaryIO]:
        parts = key.parts
        try:
            directory_fd = self._open_directory(parts[:-1], create=False)
            try:
                fd = os.open(parts[-1], _READ_FLAGS, dir_fd=directory_fd)
            finally:
                os.close(directory_fd)
        except FileNotFoundError:
            raise ObjectNotFoundError("read") from None
        except OSError as exc:
            raise StorageError("read", _reason(exc)) from None
        handle = os.fdopen(fd, "rb")
        with handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise StorageError("read", "not_a_file")
            yield handle

    def stat(self, key: StorageKey) -> ObjectInfo | None:
        parts = key.parts
        try:
            directory_fd = self._open_directory(parts[:-1], create=False)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise StorageError("stat", _reason(exc)) from None
        try:
            st = os.stat(parts[-1], dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise StorageError("stat", _reason(exc)) from None
        finally:
            os.close(directory_fd)
        if not stat.S_ISREG(st.st_mode):
            raise StorageError("stat", "not_a_file")
        return _info(st)

    def delete(self, key: StorageKey) -> bool:
        parts = key.parts
        try:
            directory_fd = self._open_directory(parts[:-1], create=False)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StorageError("delete", _reason(exc)) from None
        try:
            os.unlink(parts[-1], dir_fd=directory_fd)  # a planted link is removed, not followed
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StorageError("delete", _reason(exc)) from None
        finally:
            os.close(directory_fd)
        self._remove_if_empty(parts[:-1])
        return True

    def delete_prefix(self, prefix: StoragePrefix) -> bool:
        parts = prefix.parts
        try:
            parent_fd = self._open_directory(parts[:-1], create=False)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StorageError("delete", _reason(exc)) from None
        try:
            st = os.stat(parts[-1], dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISDIR(st.st_mode):
                raise StorageError("delete", "not_a_directory")
            # File-descriptor based on this platform (``avoids_symlink_attacks``): links inside
            # the tree are removed, never followed.
            shutil.rmtree(parts[-1], dir_fd=parent_fd)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StorageError("delete", _reason(exc)) from None
        finally:
            os.close(parent_fd)
        return True

    def iter_objects(
        self, prefix: StoragePrefix | None = None
    ) -> Iterator[tuple[StorageKey, ObjectInfo]]:
        base = prefix.parts if prefix is not None else ("workspaces",)
        try:
            base_fd = self._open_directory(base, create=False)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise StorageError("list", _reason(exc)) from None
        try:
            # onerror: an unreadable directory fails the listing instead of being skipped
            # silently (``os.fwalk``'s default), so a clean-up never misses part of the tree.
            walk = os.fwalk(".", dir_fd=base_fd, follow_symlinks=False, onerror=_raise)
            for directory, _subdirectories, names, directory_fd in walk:
                for name in names:
                    relative = PurePosixPath(*base, directory, name).as_posix()
                    try:
                        key = StorageKey(relative)
                        st = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                    except (InvalidStorageKeyError, FileNotFoundError):
                        continue
                    if stat.S_ISREG(st.st_mode):
                        yield key, _info(st)
        except OSError as exc:
            raise StorageError("list", _reason(exc)) from None
        finally:
            os.close(base_fd)

    def remove_stale_temporary_files(self, older_than: timedelta) -> int:
        cutoff = time.time() - older_than.total_seconds()
        try:
            temp_fd = self._open_directory((TEMP_DIRECTORY,), create=False)
        except FileNotFoundError:
            return 0
        except OSError as exc:
            raise StorageError("cleanup", _reason(exc)) from None
        removed = 0
        try:
            with os.scandir(temp_fd) as entries:
                for entry in entries:
                    if not entry.name.endswith(TEMP_SUFFIX):
                        continue
                    st = entry.stat(follow_symlinks=False)
                    if stat.S_ISREG(st.st_mode) and st.st_mtime < cutoff:
                        with suppress(FileNotFoundError):
                            os.unlink(entry.name, dir_fd=temp_fd)
                            removed += 1
        except OSError as exc:
            raise StorageError("cleanup", _reason(exc)) from None
        finally:
            os.close(temp_fd)
        return removed

    # ── helpers ───────────────────────────────────────────────

    def _open_directory(self, parts: Sequence[str], *, create: bool) -> int:
        """A descriptor for ``<root>/<parts>`` (the caller closes it), reached one component at
        a time without following links. Raises ``FileNotFoundError`` when a component is missing
        and ``create`` is false, and another ``OSError`` (``ELOOP``, ``ENOTDIR``) when a
        component is a link or not a directory."""
        fd = os.open(self._root, _ROOT_FLAGS)
        try:
            for part in parts:
                try:
                    child = os.open(part, _DIRECTORY_FLAGS, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    with suppress(FileExistsError):  # another writer created it first
                        os.mkdir(part, DIRECTORY_MODE, dir_fd=fd)
                    child = os.open(part, _DIRECTORY_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
        except BaseException:
            os.close(fd)
            raise
        return fd

    @staticmethod
    def _claim_and_rename(temp_fd: int, temporary: str, directory_fd: int, name: str) -> None:
        """Publish without a hard link: claim ``name`` exclusively (``FileExistsError`` if the key
        exists), then rename the complete temporary file over the claim."""
        os.close(os.open(name, _NEW_FILE_FLAGS, FILE_MODE, dir_fd=directory_fd))
        try:
            os.replace(temporary, name, src_dir_fd=temp_fd, dst_dir_fd=directory_fd)
        except BaseException:
            with suppress(OSError):
                os.unlink(name, dir_fd=directory_fd)
            raise

    @staticmethod
    def _write_temporary(
        directory_fd: int, name: str, chunks: Iterable[bytes], max_bytes: int
    ) -> int:
        fd = os.open(name, _NEW_FILE_FLAGS, FILE_MODE, dir_fd=directory_fd)
        size = 0
        with os.fdopen(fd, "wb") as handle:
            for chunk in chunks:
                size += len(chunk)
                if size > max_bytes:
                    raise ObjectTooLargeError
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        return size

    def _remove_if_empty(self, directory: Sequence[str]) -> None:
        """Remove an object's own directory once it is empty (best effort: a directory that is
        not empty, already gone or unremovable is left alone)."""
        try:
            parent_fd = self._open_directory(directory[:-1], create=False)
        except OSError:
            return
        try:
            with suppress(OSError):
                os.rmdir(directory[-1], dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
