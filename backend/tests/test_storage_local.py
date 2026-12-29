"""LocalStorage (ADR-0012, points 1-3): keys, containment, atomic private writes, deletion.

Every test uses its own temporary root. "Outside" directories next to the root stand in for the
rest of the filesystem, and are checked to be untouched.
"""

import errno
import os
import shutil
import stat
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple

import pytest

from visioniq.storage.base import (
    InsufficientStorageError,
    ObjectExistsError,
    ObjectNotFoundError,
    ObjectTooLargeError,
    StorageError,
)
from visioniq.storage.keys import (
    InvalidStorageKeyError,
    StorageKey,
    StoragePrefix,
    media_original_key,
    media_prefix,
    parse_media_original_key,
    workspace_prefix,
)
from visioniq.storage.local import LocalStorage

WORKSPACE = uuid.UUID("0192f0c1-0000-7000-8000-000000000001")
MEDIA = uuid.UUID("0192f0c1-0000-7000-8000-0000000000aa")
KEY = media_original_key(WORKSPACE, MEDIA, "jpg")


class Layout(NamedTuple):
    root: Path
    outside: Path
    storage: LocalStorage


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    root, outside = tmp_path / "media", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"outside")
    return Layout(root, outside, LocalStorage(root, min_free_bytes=0))


def write(
    storage: LocalStorage, key: StorageKey = KEY, data: bytes = b"image", limit: int = 1024
) -> int:
    return storage.write(key, [data], max_bytes=limit)


def read(storage: LocalStorage, key: StorageKey = KEY) -> bytes:
    with storage.open(key) as handle:
        return handle.read()


def files_under(path: Path) -> list[str]:
    return sorted(str(p.relative_to(path)) for p in path.rglob("*") if not p.is_dir())


# ── keys ──────────────────────────────────────────────────────


def test_media_key_layout() -> None:
    assert str(KEY) == f"workspaces/{WORKSPACE}/media/{MEDIA}/original.jpg"
    ids = parse_media_original_key(KEY)
    assert ids is not None
    assert (ids.workspace_id, ids.media_id) == (WORKSPACE, MEDIA)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "/etc/passwd",
        "../etc/passwd",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/../../../../etc/passwd",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/original.jpg/..",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/./original.jpg",
        f"workspaces/{WORKSPACE}//media/{MEDIA}/original.jpg",
        f"workspaces\\{WORKSPACE}\\media\\{MEDIA}\\original.jpg",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/original.exe",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/photo.jpg",
        f"workspaces/{str(WORKSPACE).upper()}/media/{MEDIA}/original.jpg",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/original.jpg\n",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/original.jpg\x00.png",
        f"workspaces/{WORKSPACE}/media/{MEDIA}/originał.jpg",
        f".tmp/{MEDIA}.part",
        f"workspaces/{WORKSPACE}/analyses/{MEDIA}/../x.png",
    ],
)
def test_keys_outside_the_grammar_cannot_be_built(value: str) -> None:
    with pytest.raises(InvalidStorageKeyError) as caught:
        StorageKey(value)
    assert value not in str(caught.value) or not value


def test_prefixes_follow_the_same_grammar() -> None:
    assert str(workspace_prefix(WORKSPACE)) == f"workspaces/{WORKSPACE}"
    assert str(media_prefix(WORKSPACE, MEDIA)) == f"workspaces/{WORKSPACE}/media/{MEDIA}"
    for value in ("workspaces", "workspaces/", f"workspaces/{WORKSPACE}/media", "..", "/"):
        with pytest.raises(InvalidStorageKeyError):
            StoragePrefix(value)


def test_extension_must_be_an_image_format() -> None:
    with pytest.raises(InvalidStorageKeyError):
        media_original_key(WORKSPACE, MEDIA, "html")


# ── writes ────────────────────────────────────────────────────


def test_write_then_read_round_trips(layout: Layout) -> None:
    assert write(layout.storage, data=b"0123456789") == 10
    assert read(layout.storage) == b"0123456789"
    info = layout.storage.stat(KEY)
    assert info is not None
    assert info.size_bytes == 10


def test_files_are_0600_and_directories_0700(layout: Layout) -> None:
    write(layout.storage)

    path = layout.root.joinpath(*KEY.parts)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for directory in (
        path.parent,
        path.parent.parent,
        layout.root / "workspaces",
        layout.root / ".tmp",
    ):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_existing_objects_are_never_overwritten(layout: Layout) -> None:
    write(layout.storage, data=b"first")

    with pytest.raises(ObjectExistsError):
        write(layout.storage, data=b"second")
    assert read(layout.storage) == b"first"
    assert files_under(layout.root / ".tmp") == []


def test_size_limit_is_enforced_while_streaming_and_leaves_nothing(layout: Layout) -> None:
    def chunks() -> list[bytes]:
        return [b"x" * 600, b"x" * 600, b"never written"]

    with pytest.raises(ObjectTooLargeError):
        layout.storage.write(KEY, chunks(), max_bytes=1000)
    assert layout.storage.stat(KEY) is None
    assert files_under(layout.root) == []  # no temporary file, no object
    assert not (layout.root / "workspaces").exists()  # directories are created only on success


def test_a_failed_write_never_exposes_a_partial_object(layout: Layout) -> None:
    def failing() -> object:
        yield b"partial"
        raise OSError(5, "disk error", "/private/should/not/leak")

    with pytest.raises(StorageError) as caught:
        layout.storage.write(KEY, failing(), max_bytes=1000)  # type: ignore[arg-type]
    assert caught.value.reason == "EIO"
    assert "/private" not in str(caught.value)
    assert layout.storage.stat(KEY) is None
    assert files_under(layout.root) == []


def test_errors_never_contain_paths(layout: Layout) -> None:
    layout.root.chmod(0o500)
    try:
        with pytest.raises(StorageError) as caught:
            write(layout.storage)
    finally:
        layout.root.chmod(0o700)
    assert caught.value.reason == "EACCES"
    assert str(layout.root) not in str(caught.value)
    assert "/" not in str(caught.value)


def test_missing_root_is_a_storage_error(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path / "missing", min_free_bytes=0)
    with pytest.raises(StorageError) as caught:
        write(storage)
    assert caught.value.reason == "ENOENT"


# ── symbolic links are never followed ─────────────────────────


def _plant_link(layout: Layout, *parts: str) -> Path:
    """Make ``<root>/<parts>`` a link to the outside directory."""
    link = layout.root.joinpath(*parts)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(layout.outside, target_is_directory=True)
    return link


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_links_in_the_key_path_are_refused_for_every_operation(layout: Layout, depth: int) -> None:
    _plant_link(layout, *KEY.parts[:depth])
    before = files_under(layout.outside)

    with pytest.raises(StorageError):
        write(layout.storage)
    with pytest.raises(StorageError):
        read(layout.storage)
    with pytest.raises(StorageError):
        layout.storage.stat(KEY)
    with pytest.raises(StorageError):
        layout.storage.delete(KEY)

    assert files_under(layout.outside) == before


def test_a_link_planted_as_the_object_is_not_followed(layout: Layout) -> None:
    write(layout.storage)
    path = layout.root.joinpath(*KEY.parts)
    path.unlink()
    path.symlink_to(layout.outside / "secret.txt")

    with pytest.raises(StorageError):
        read(layout.storage)
    with pytest.raises(StorageError):
        layout.storage.stat(KEY)
    assert layout.storage.delete(KEY) is True  # removes the link itself
    assert (layout.outside / "secret.txt").read_bytes() == b"outside"


def test_temporary_directory_link_is_refused(layout: Layout) -> None:
    _plant_link(layout, ".tmp")

    with pytest.raises(StorageError):
        write(layout.storage)
    assert files_under(layout.outside) == ["secret.txt"]


def test_a_fifo_under_a_key_does_not_block_reads(layout: Layout) -> None:
    write(layout.storage)
    path = layout.root.joinpath(*KEY.parts)
    path.unlink()
    os.mkfifo(path)

    with pytest.raises(StorageError):
        read(layout.storage)


# ── deletion ──────────────────────────────────────────────────


def test_delete_removes_the_object_and_its_empty_directory(layout: Layout) -> None:
    write(layout.storage)

    assert layout.storage.delete(KEY) is True
    assert layout.storage.stat(KEY) is None
    assert not layout.root.joinpath(*KEY.parts[:-1]).exists()
    assert layout.root.joinpath(*KEY.parts[:3]).exists()  # workspaces/{id}/media stays
    assert layout.storage.delete(KEY) is False  # idempotent


def test_reading_a_missing_object(layout: Layout) -> None:
    with pytest.raises(ObjectNotFoundError):
        read(layout.storage)


def test_delete_prefix_removes_a_workspace_without_following_links(layout: Layout) -> None:
    other = media_original_key(WORKSPACE, uuid.UUID(int=MEDIA.int + 1), "png")
    write(layout.storage)
    write(layout.storage, other)
    _plant_link(layout, "workspaces", str(WORKSPACE), "media", "link-to-outside")
    (layout.root / "workspaces" / str(WORKSPACE) / "file-link").symlink_to(
        layout.outside / "secret.txt"
    )

    assert layout.storage.delete_prefix(workspace_prefix(WORKSPACE)) is True
    assert not (layout.root / "workspaces" / str(WORKSPACE)).exists()
    assert files_under(layout.outside) == ["secret.txt"]
    assert (layout.outside / "secret.txt").read_bytes() == b"outside"
    assert layout.storage.delete_prefix(workspace_prefix(WORKSPACE)) is False


def test_delete_prefix_refuses_a_linked_prefix(layout: Layout) -> None:
    _plant_link(layout, "workspaces", str(WORKSPACE))

    with pytest.raises(StorageError):
        layout.storage.delete_prefix(workspace_prefix(WORKSPACE))
    assert files_under(layout.outside) == ["secret.txt"]


# ── listing and clean-up ──────────────────────────────────────


def test_iter_objects_lists_valid_keys_only(layout: Layout) -> None:
    write(layout.storage)
    stray = layout.root / "workspaces" / str(WORKSPACE) / "media" / "not-a-key.txt"
    stray.write_bytes(b"x")
    _plant_link(layout, "workspaces", str(WORKSPACE), "media", str(uuid.UUID(int=1)))

    listed = [key for key, _ in layout.storage.iter_objects()]

    assert listed == [KEY]
    assert [key for key, _ in layout.storage.iter_objects(media_prefix(WORKSPACE, MEDIA))] == [KEY]


def test_stale_temporary_files_are_removed(layout: Layout) -> None:
    temp = layout.root / ".tmp"
    temp.mkdir(mode=0o700)
    old, fresh, other = temp / "a.part", temp / "b.part", temp / "keep.txt"
    for path in (old, fresh, other):
        path.write_bytes(b"x")
    hour_ago = time.time() - 3600
    os.utime(old, (hour_ago, hour_ago))
    os.utime(other, (hour_ago, hour_ago))

    assert layout.storage.remove_stale_temporary_files(timedelta(minutes=30)) == 1
    assert sorted(p.name for p in temp.iterdir()) == ["b.part", "keep.txt"]


# ── capacity ──────────────────────────────────────────────────


def test_capacity_guard(layout: Layout, monkeypatch: pytest.MonkeyPatch) -> None:
    class Usage(NamedTuple):
        total: int
        used: int
        free: int

    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10_000, 4_000, 6_000))
    storage = LocalStorage(layout.root, min_free_bytes=5_000)

    storage.ensure_capacity(1_000)
    with pytest.raises(InsufficientStorageError):
        storage.ensure_capacity(1_001)


# ── error paths ───────────────────────────────────────────────


def test_missing_objects_and_directories_are_not_errors(layout: Layout) -> None:
    assert layout.storage.stat(KEY) is None  # no directories at all
    assert layout.storage.delete(KEY) is False
    assert layout.storage.delete_prefix(media_prefix(WORKSPACE, MEDIA)) is False
    assert list(layout.storage.iter_objects()) == []
    assert layout.storage.remove_stale_temporary_files(timedelta(0)) == 0

    write(layout.storage, media_original_key(WORKSPACE, MEDIA, "png"))  # same directory, other name
    assert layout.storage.stat(KEY) is None
    assert layout.storage.delete(KEY) is False


def test_a_directory_or_file_in_the_wrong_place_is_an_error(layout: Layout) -> None:
    layout.root.joinpath(*KEY.parts).mkdir(parents=True)
    with pytest.raises(StorageError) as caught:
        layout.storage.stat(KEY)
    assert caught.value.reason == "not_a_file"
    with pytest.raises(StorageError):
        layout.storage.delete(KEY)

    prefix_path = layout.root / "workspaces" / str(uuid.UUID(int=7))
    prefix_path.parent.mkdir(exist_ok=True)
    prefix_path.write_bytes(b"not a directory")
    with pytest.raises(StorageError) as caught:
        layout.storage.delete_prefix(workspace_prefix(uuid.UUID(int=7)))
    assert caught.value.reason == "not_a_directory"


def test_unreadable_volume_information_is_a_storage_error(
    layout: Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(path: object) -> object:
        raise OSError(5, "I/O error", "/private/path")

    monkeypatch.setattr(shutil, "disk_usage", failing)
    with pytest.raises(StorageError) as caught:
        layout.storage.ensure_capacity(1)
    assert (caught.value.operation, caught.value.reason) == ("capacity", "EIO")


def test_an_unreadable_directory_is_a_storage_error(layout: Layout) -> None:
    write(layout.storage)
    media_dir = layout.root / "workspaces" / str(WORKSPACE)
    media_dir.chmod(0o000)
    try:
        for operation in (
            lambda: layout.storage.stat(KEY),
            lambda: read(layout.storage),
            lambda: layout.storage.delete(KEY),
            lambda: list(layout.storage.iter_objects()),
            lambda: layout.storage.delete_prefix(media_prefix(WORKSPACE, MEDIA)),
        ):
            with pytest.raises(StorageError) as caught:
                operation()
            assert caught.value.reason == "EACCES"
    finally:
        media_dir.chmod(0o700)


# ── filesystems without hard links (Azure Files over SMB) ─────


@pytest.fixture
def no_hard_links(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """os.link fails as on an Azure Files SMB mount; records each attempt."""
    attempts: list[str] = []

    def unsupported(*args: object, **kwargs: object) -> None:
        attempts.append("link")
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(os, "link", unsupported)
    return attempts


def test_without_hard_links_a_write_round_trips_privately(
    layout: Layout, no_hard_links: list[str]
) -> None:
    assert write(layout.storage, data=b"0123456789") == 10
    assert no_hard_links == ["link"]
    assert read(layout.storage) == b"0123456789"
    path = layout.root.joinpath(*KEY.parts)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert files_under(layout.root / ".tmp") == []


def test_without_hard_links_existing_objects_are_never_overwritten(
    layout: Layout, no_hard_links: list[str]
) -> None:
    write(layout.storage, data=b"first")

    with pytest.raises(ObjectExistsError):
        write(layout.storage, data=b"second")
    assert read(layout.storage) == b"first"
    assert files_under(layout.root / ".tmp") == []


def test_without_hard_links_a_link_planted_as_the_object_is_not_followed(
    layout: Layout, no_hard_links: list[str]
) -> None:
    directory = layout.root.joinpath(*KEY.parts[:-1])
    directory.mkdir(parents=True)
    (directory / KEY.parts[-1]).symlink_to(layout.outside / "secret.txt")

    with pytest.raises(ObjectExistsError):
        write(layout.storage, data=b"planted")
    assert (layout.outside / "secret.txt").read_bytes() == b"outside"


def test_without_hard_links_a_failed_rename_leaves_no_object(
    layout: Layout, no_hard_links: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EIO, "disk error", "/private/should/not/leak")

    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(StorageError) as caught:
        write(layout.storage)
    assert caught.value.reason == "EIO"
    assert "/private" not in str(caught.value)
    assert layout.storage.stat(KEY) is None  # the claim was removed
    assert files_under(layout.root / ".tmp") == []


def test_other_link_errors_are_not_retried_without_a_link(
    layout: Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr(os, "link", failing)
    with pytest.raises(StorageError) as caught:
        write(layout.storage)
    assert caught.value.reason == "EIO"
    assert layout.storage.stat(KEY) is None


def test_without_hard_links_concurrent_writers_of_one_key_leave_exactly_one_whole_object(
    layout: Layout, no_hard_links: list[str]
) -> None:
    import threading

    writers = 8
    barrier = threading.Barrier(writers)
    outcomes: dict[int, str] = {}

    def writer(index: int) -> None:
        payload = bytes([index]) * 4096
        barrier.wait()
        try:
            write(layout.storage, data=payload, limit=8192)
            outcomes[index] = "stored"
        except ObjectExistsError:
            outcomes[index] = "exists"

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    winners = [index for index, outcome in outcomes.items() if outcome == "stored"]
    assert len(winners) == 1 and len(outcomes) == writers
    assert read(layout.storage) == bytes([winners[0]]) * 4096  # whole, and the winner's
    assert files_under(layout.root / ".tmp") == []
