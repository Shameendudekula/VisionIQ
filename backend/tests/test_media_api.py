"""``/api/v1/media`` against the real app (visioniq_test, Redis DB 15, a temporary media root).

Two real users, Alice and Bob, sign up and sign in. The tests cover the HTTP contract (statuses,
codes, headers), workspace isolation, authentication and CSRF, every rejection path, the D16
limit boundaries, and the consistency of database rows and stored files when storage or the
database fails (ADR-0012, point 5).
"""

import asyncio
import errno
import hashlib
import os
import shutil
import stat
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import quote

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image, ImageOps
from redis.asyncio import Redis
from sqlalchemy.exc import OperationalError

from tests import media_support as ms
from tests.auth_support import csrf_headers, login, patch_auth_resources, sign_up, sql
from tests.conftest import JSON_LOGGING, SAME_ORIGIN, LogReader, make_settings, running_client
from visioniq.main import create_app
from visioniq.modules.media import service as media_service
from visioniq.modules.media.cleanup import remove_orphaned_media
from visioniq.modules.media.repository import MediaRepository
from visioniq.modules.media.service import MediaService
from visioniq.storage.base import StorageError
from visioniq.storage.local import LocalStorage

pytestmark = pytest.mark.integration

ALICE = "alice@example.com"
BOB = "bob@example.com"
MEDIA = "/api/v1/media"
MAX_BYTES = 20 * 1024 * 1024
CONTENT_TYPES = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
BUILDERS: dict[str, Callable[..., bytes]] = {"jpg": ms.jpeg, "png": ms.png, "webp": ms.webp}


@dataclass
class Member:
    client: httpx.AsyncClient
    workspace_id: str


@dataclass
class MediaApp:
    app: FastAPI
    root: Path
    alice: Member
    bob: Member
    anonymous: httpx.AsyncClient

    def stored_files(self) -> list[Path]:
        return sorted(p for p in self.root.rglob("*") if p.is_file() and ".tmp" not in p.parts)


MediaAppFactory = Callable[..., AbstractAsyncContextManager[MediaApp]]


@pytest.fixture
def media_app_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
) -> MediaAppFactory:
    patch_auth_resources(monkeypatch, redis_namespace)

    @asynccontextmanager
    async def factory(**overrides: object) -> AsyncIterator[MediaApp]:
        root = tmp_path / "media"
        app = create_app(make_settings(root, email_backend="memory", **overrides))
        async with running_client(app) as anonymous:
            await sign_up(anonymous, ALICE)
            await sign_up(anonymous, BOB)
            anonymous.cookies.clear()
            alice, bob = await _member(app, ALICE), await _member(app, BOB)
            try:
                yield MediaApp(app=app, root=root, alice=alice, bob=bob, anonymous=anonymous)
            finally:
                await alice.client.aclose()
                await bob.client.aclose()

    return factory


@pytest.fixture
async def media_app(media_app_factory: MediaAppFactory) -> AsyncIterator[MediaApp]:
    async with media_app_factory() as running:
        yield running


async def _member(app: FastAPI, email: str) -> Member:
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")
    response = await login(client, email)
    assert response.status_code == 200
    return Member(client=client, workspace_id=response.json()["workspace"]["id"])


def entries(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


class TrackedBody:
    """A streamed request body that records whether the server started reading it."""

    def __init__(self, data: bytes, *, chunk: int = 64 * 1024, delay_s: float = 0.0) -> None:
        self.data, self.chunk, self.delay_s = data, chunk, delay_s
        self.started = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.started = True
        for start in range(0, len(self.data), self.chunk):
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield self.data[start : start + self.chunk]


async def upload(
    member: Member | httpx.AsyncClient,
    data: bytes | TrackedBody,
    content_type: str | None = "image/png",
    *,
    name: str | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    client = member.client if isinstance(member, Member) else member
    sent = {**csrf_headers(client)}
    if content_type is not None:
        sent["Content-Type"] = content_type
    if name is not None:
        # As a browser's encodeURIComponent: "/" is not an RFC 8187 attr-char either.
        sent["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(name, safe='')}"
    sent.update(headers or {})
    return await client.post(MEDIA, content=data, headers=sent)


def rows() -> list[Any]:
    return sql(
        "SELECT id::text, workspace_id::text, storage_key, content_type, size_bytes, "
        "encode(sha256, 'hex'), width, height, orientation, display_name FROM media_assets "
        "ORDER BY created_at"
    )


def error(response: httpx.Response) -> dict[str, Any]:
    body = dict(response.json()["error"])
    body.pop("request_id")
    return body


# ── upload ────────────────────────────────────────────────────


@pytest.mark.parametrize("extension", ["jpg", "png", "webp"])
async def test_upload_stores_a_cleaned_image_and_returns_its_metadata(
    media_app: MediaApp, extension: str
) -> None:
    original = BUILDERS[extension](size=(40, 30), exif=ms.exif_block(6))

    response = await upload(
        media_app.alice, original, CONTENT_TYPES[extension], name="Beach day.jpeg"
    )

    assert response.status_code == 201
    body = response.json()
    assert response.headers["location"] == f"{MEDIA}/{body['id']}"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert set(body) == {
        "id",
        "display_name",
        "content_type",
        "size_bytes",
        "width",
        "height",
        "orientation",
        "sha256",
        "created_at",
    }
    assert (
        body["display_name"] == "Beach day.jpeg"
    )  # display only; the stored extension is detected
    assert body["content_type"] == CONTENT_TYPES[extension]
    assert (body["width"], body["height"], body["orientation"]) == (30, 40, 6)  # as displayed

    [path] = media_app.stored_files()
    stored = path.read_bytes()
    assert path.relative_to(media_app.root).as_posix() == (
        f"workspaces/{media_app.alice.workspace_id}/media/{body['id']}/original.{extension}"
    )
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert body["size_bytes"] == len(stored)
    assert body["sha256"] == hashlib.sha256(stored).hexdigest()
    for marker in ms.MARKERS.values():
        assert marker not in stored
    upright = ImageOps.exif_transpose(ms.decoded(stored))
    assert upright is not None
    assert upright.size == (body["width"], body["height"])

    [row] = rows()
    assert row[:3] == (
        body["id"],
        media_app.alice.workspace_id,
        path.relative_to(media_app.root).as_posix(),
    )
    assert row[3:] == (
        CONTENT_TYPES[extension],
        len(stored),
        body["sha256"],
        30,
        40,
        6,
        "Beach day.jpeg",
    )


async def test_upload_without_a_file_name_gets_a_generic_one(media_app: MediaApp) -> None:
    response = await upload(media_app.alice, ms.webp(), "image/webp")

    assert response.status_code == 201
    assert response.json()["display_name"] == "image.webp"


async def test_path_like_file_names_never_reach_the_filesystem(
    media_app: MediaApp, tmp_path: Path
) -> None:
    response = await upload(media_app.alice, ms.png(), name="../../../outside/evil\u202egnp.sh")

    assert response.status_code == 201
    assert response.json()["display_name"] == "evilgnp.sh"
    assert entries(tmp_path) == ["media"]  # nothing was created outside the media root
    [path] = media_app.stored_files()
    assert path.name == "original.png"


async def test_an_unreadable_file_name_header_is_refused(media_app: MediaApp) -> None:
    response = await upload(
        media_app.alice,
        ms.png(),
        headers={"Content-Disposition": "attachment; filename*=UTF-8''%FF.png"},
    )

    assert response.status_code == 422
    assert error(response)["code"] == "file_name_invalid"
    assert rows() == []
    assert media_app.stored_files() == []


# ── duplicates ────────────────────────────────────────────────


async def test_identical_content_is_stored_once_per_workspace(media_app: MediaApp) -> None:
    first = await upload(
        media_app.alice, ms.jpeg(exif=ms.exif_block(3)), "image/jpeg", name="a.jpg"
    )
    # Different camera metadata, same pixels and orientation: identical once cleaned.
    again = ms.jpeg(
        exif=ms.exif_block(3, byte_order="II"), extra_segments=[ms.jpeg_segment(0xFE, b"other")]
    )
    second = await upload(media_app.alice, again, "image/jpeg", name="b.jpg")

    assert (first.status_code, second.status_code) == (201, 200)
    assert second.json() == first.json()
    assert "location" not in second.headers
    assert len(rows()) == 1
    assert len(media_app.stored_files()) == 1

    # Another workspace gets its own copy: duplicates are never detected across workspaces.
    bobs = await upload(media_app.bob, ms.jpeg(exif=ms.exif_block(3)), "image/jpeg")
    assert bobs.status_code == 201
    assert bobs.json()["id"] != first.json()["id"]


async def test_concurrent_identical_uploads_keep_one_copy(media_app: MediaApp) -> None:
    data = ms.png(size=(64, 64))

    responses = await asyncio.gather(*(upload(media_app.alice, data) for _ in range(2)))

    assert sorted(r.status_code for r in responses) == [200, 201]
    assert responses[0].json()["id"] == responses[1].json()["id"]
    assert len(rows()) == 1
    assert len(media_app.stored_files()) == 1


async def test_a_duplicate_caught_by_the_unique_constraint_discards_its_object(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await upload(media_app.alice, ms.png())
    real = MediaRepository.find_by_sha256
    calls = 0

    async def miss_once(self: Any, scope: Any, digest: bytes) -> Any:
        nonlocal calls
        calls += 1
        return None if calls == 1 else await real(self, scope, digest)

    monkeypatch.setattr(MediaRepository, "find_by_sha256", miss_once)
    second = await upload(media_app.alice, ms.png())

    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert len(rows()) == 1
    assert len(media_app.stored_files()) == 1


# ── read and list ─────────────────────────────────────────────


async def test_read_returns_the_metadata(media_app: MediaApp) -> None:
    created = (await upload(media_app.alice, ms.png())).json()

    response = await media_app.alice.client.get(f"{MEDIA}/{created['id']}")

    assert response.status_code == 200
    assert response.json() == created
    assert response.headers["cache-control"] == "no-store"


async def test_list_pages_through_newest_first(media_app: MediaApp) -> None:
    ids = []
    for index in range(5):
        created = await upload(media_app.alice, ms.png(size=(8 + index, 8)), name=f"{index}.png")
        ids.append(created.json()["id"])
    await upload(media_app.bob, ms.png(size=(99, 9)))

    seen, cursor, pages = [], None, 0
    while True:
        params: dict[str, str | int] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        response = await media_app.alice.client.get(MEDIA, params=params)
        assert response.status_code == 200
        page = response.json()
        seen += [item["id"] for item in page["items"]]
        pages += 1
        cursor = page["next_cursor"]
        if cursor is None:
            break

    assert seen == ids[::-1]
    assert pages == 3


async def test_list_defaults_and_bounds(media_app: MediaApp) -> None:
    empty = await media_app.alice.client.get(MEDIA)
    assert empty.json() == {"items": [], "next_cursor": None}

    for params, code in (
        ({"limit": 0}, "validation_error"),
        ({"limit": 101}, "validation_error"),
        ({"cursor": "not-a-cursor"}, "cursor_invalid"),
        ({"cursor": "x" * 201}, "validation_error"),
    ):
        response = await media_app.alice.client.get(MEDIA, params=params)
        assert response.status_code == 422, params
        assert error(response)["code"] == code


# ── delete ────────────────────────────────────────────────────


async def test_delete_removes_the_row_and_the_file(media_app: MediaApp) -> None:
    created = (await upload(media_app.alice, ms.png())).json()

    response = await media_app.alice.client.delete(
        f"{MEDIA}/{created['id']}", headers=csrf_headers(media_app.alice.client)
    )

    assert response.status_code == 204
    assert rows() == []
    assert media_app.stored_files() == []
    assert (await media_app.alice.client.get(f"{MEDIA}/{created['id']}")).status_code == 404
    again = await media_app.alice.client.delete(
        f"{MEDIA}/{created['id']}", headers=csrf_headers(media_app.alice.client)
    )
    assert again.status_code == 404


# ── workspace isolation and authentication ────────────────────


async def test_another_workspaces_media_is_not_found(media_app: MediaApp) -> None:
    created = (await upload(media_app.alice, ms.png())).json()
    unknown = "0192f0c1-0000-7000-8000-000000000000"
    bob = media_app.bob.client

    foreign_get = await bob.get(f"{MEDIA}/{created['id']}")
    unknown_get = await bob.get(f"{MEDIA}/{unknown}")
    foreign_delete = await bob.delete(f"{MEDIA}/{created['id']}", headers=csrf_headers(bob))
    unknown_delete = await bob.delete(f"{MEDIA}/{unknown}", headers=csrf_headers(bob))

    for response in (foreign_get, unknown_get, foreign_delete, unknown_delete):
        assert response.status_code == 404
        assert error(response) == {
            "code": "not_found",
            "message": "The requested resource was not found.",
            "details": None,
        }
    assert (await bob.get(MEDIA)).json()["items"] == []
    assert len(rows()) == 1
    assert len(media_app.stored_files()) == 1


@pytest.mark.parametrize(
    "media_id", ["not-a-uuid", "..", "%2e%2e%2f%2e%2e%2fetc%2fpasswd", "1" * 300]
)
async def test_malformed_identifiers_are_not_found(media_app: MediaApp, media_id: str) -> None:
    response = await media_app.alice.client.get(f"{MEDIA}/{media_id}")

    assert response.status_code == 404
    assert media_id not in response.text


async def test_without_a_session_everything_is_401_and_the_body_is_not_read(
    media_app: MediaApp,
) -> None:
    created = (await upload(media_app.alice, ms.png())).json()
    body = TrackedBody(ms.png(size=(20, 20)))

    responses = [
        await media_app.anonymous.post(
            MEDIA, content=body, headers={**SAME_ORIGIN, "Content-Type": "image/png"}
        ),
        await media_app.anonymous.get(MEDIA),
        await media_app.anonymous.get(f"{MEDIA}/{created['id']}"),
        await media_app.anonymous.delete(f"{MEDIA}/{created['id']}", headers=SAME_ORIGIN),
    ]

    assert [r.status_code for r in responses] == [401, 401, 401, 401]
    assert all(error(r)["code"] == "unauthenticated" for r in responses)
    assert not body.started
    assert len(rows()) == 1
    assert len(media_app.stored_files()) == 1


async def test_state_changing_requests_need_the_csrf_token(media_app: MediaApp) -> None:
    created = (await upload(media_app.alice, ms.png())).json()
    client = media_app.alice.client

    posted = await client.post(
        MEDIA, content=ms.webp(), headers={**SAME_ORIGIN, "Content-Type": "image/webp"}
    )
    deleted = await client.delete(f"{MEDIA}/{created['id']}", headers=SAME_ORIGIN)
    cross_site = await client.post(
        MEDIA,
        content=ms.webp(),
        headers={
            **csrf_headers(client),
            "Origin": "https://evil.example",
            "Content-Type": "image/webp",
        },
    )

    assert [r.status_code for r in (posted, deleted, cross_site)] == [403, 403, 403]
    assert len(rows()) == 1


# ── rejections ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "content_type",
    [
        None,
        "image/gif",
        "image/svg+xml",
        "application/octet-stream",
        "multipart/form-data; boundary=x",
        "text/html",
    ],
)
async def test_other_declared_types_are_refused_before_reading(
    media_app: MediaApp, content_type: str | None
) -> None:
    body = TrackedBody(ms.png())

    response = await upload(media_app.alice, body, content_type)

    assert response.status_code == 415
    assert error(response)["code"] == "unsupported_media_type"
    assert not body.started


@pytest.mark.parametrize(
    ("data", "content_type", "status", "code"),
    [
        (ms.png(), "image/jpeg", 415, "media_type_mismatch"),
        (ms.jpeg(), "image/webp", 415, "media_type_mismatch"),
        (ms.encoded(ms.pattern((8, 8)), "GIF"), "image/png", 415, "unsupported_media_type"),
        (b"", "image/png", 415, "unsupported_media_type"),
        (b"<html><script>alert(1)</script></html>", "image/jpeg", 415, "unsupported_media_type"),
        (ms.jpeg()[:200], "image/jpeg", 422, "image_invalid"),
        (ms.png_claiming(64, 64, data_bytes=10), "image/png", 422, "image_invalid"),
        (ms.png_claiming(100_000, 100_000), "image/png", 422, "image_too_many_pixels"),
    ],
    ids=[
        "png-as-jpeg",
        "jpeg-as-webp",
        "gif",
        "empty",
        "html",
        "truncated-jpeg",
        "short-png",
        "bomb",
    ],
)
async def test_invalid_content_is_refused_and_nothing_is_stored(
    media_app: MediaApp, data: bytes, content_type: str, status: int, code: str
) -> None:
    response = await upload(media_app.alice, data, content_type)

    assert response.status_code == status
    assert error(response)["code"] == code
    assert rows() == []
    assert media_app.stored_files() == []
    assert not any((media_app.root / ".tmp").glob("*"))  # no temporary file left behind


async def test_size_limit_boundary(media_app: MediaApp) -> None:
    exact = ms.png_padded_to(MAX_BYTES)
    assert len(exact) == 20_971_520

    accepted = await upload(media_app.alice, exact)
    refused = await upload(media_app.alice, ms.png_padded_to(MAX_BYTES + 1))

    assert accepted.status_code == 201
    assert refused.status_code == 413
    assert error(refused) == {
        "code": "payload_too_large",
        "message": "The image is larger than 20 MiB.",
        "details": None,
    }
    assert refused.headers["connection"] == "close"
    assert len(rows()) == 1


async def test_a_declared_oversize_is_refused_before_reading(media_app: MediaApp) -> None:
    body = TrackedBody(b"")

    response = await upload(media_app.alice, body, headers={"Content-Length": str(MAX_BYTES + 1)})

    assert response.status_code == 413
    assert not body.started


async def test_a_streamed_oversize_is_refused_while_reading(media_app: MediaApp) -> None:
    body = TrackedBody(ms.png_padded_to(MAX_BYTES + 64 * 1024), chunk=1024 * 1024)

    response = await upload(media_app.alice, body)  # chunked: no Content-Length

    assert response.status_code == 413
    assert body.started
    assert rows() == []
    assert media_app.stored_files() == []


async def test_pixel_limit_boundary(media_app: MediaApp) -> None:
    at_limit = ms.encoded(Image.new("1", (8_000, 5_000)), "PNG")  # 40,000,000 pixels
    over_limit = ms.encoded(Image.new("1", (40_000_001, 1)), "PNG")

    accepted = await upload(media_app.alice, at_limit)
    refused = await upload(media_app.alice, over_limit)

    assert accepted.status_code == 201
    assert (accepted.json()["width"], accepted.json()["height"]) == (8_000, 5_000)
    assert refused.status_code == 422
    assert error(refused) == {
        "code": "image_too_many_pixels",
        "message": "The image has more than 40,000,000 pixels.",
        "details": None,
    }


async def test_a_slow_upload_times_out(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(media_service, "UPLOAD_BODY_TIMEOUT_S", 0.2)
    body = TrackedBody(ms.png(size=(64, 64)), chunk=64, delay_s=0.5)

    response = await upload(media_app.alice, body)

    assert response.status_code == 408
    assert error(response)["code"] == "request_timeout"
    assert rows() == []
    assert media_app.stored_files() == []


async def test_uploads_beyond_the_concurrency_cap_get_503(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(media_service, "UPLOAD_SLOT_WAIT_S", 0.05)
    slots = media_app.app.state.media.upload_slots
    for _ in range(2):  # the default upload_concurrency
        await slots.acquire()
    body = TrackedBody(ms.png())
    try:
        response = await upload(media_app.alice, body)
    finally:
        for _ in range(2):
            slots.release()

    assert response.status_code == 503
    assert error(response)["code"] == "service_unavailable"
    assert not body.started


# ── storage and database failures ─────────────────────────────


async def test_low_disk_space_refuses_uploads_before_reading(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Usage(NamedTuple):
        total: int
        used: int
        free: int

    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(2**40, 2**40 - 2**30, 2**30))
    body = TrackedBody(ms.png())

    response = await upload(media_app.alice, body)

    assert response.status_code == 503
    assert not body.started
    assert rows() == []


async def test_a_storage_failure_leaves_no_row(media_app: MediaApp) -> None:
    media_app.root.chmod(0o500)
    try:
        response = await upload(media_app.alice, ms.png())
    finally:
        media_app.root.chmod(0o700)

    assert response.status_code == 503
    assert error(response) == {
        "code": "storage_unavailable",
        "message": (
            "File storage is unavailable right now, so nothing was changed. Please try again later."
        ),
        "details": None,
    }
    assert str(media_app.root) not in response.text
    assert rows() == []
    assert media_app.stored_files() == []


def _fail_session(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """Make the media service's ``flush`` or ``commit`` fail as a lost connection would. Only the
    media service's session is affected; authentication has already run."""
    original_init = MediaService.__init__

    def init(self: MediaService, session: Any, media: Any) -> None:
        original_init(self, session, media)

        async def failing(*args: object) -> None:
            raise OperationalError("statement", {}, Exception("connection lost"))

        setattr(session, method, failing)

    monkeypatch.setattr(MediaService, "__init__", init)


async def test_a_failed_insert_removes_the_stored_object(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_session(monkeypatch, "flush")

    response = await upload(media_app.alice, ms.png())

    assert response.status_code == 503
    assert rows() == []
    assert media_app.stored_files() == []


async def test_an_unknown_commit_outcome_keeps_the_object_for_the_cleanup_task(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = (await upload(media_app.alice, ms.webp(), "image/webp")).json()
    _fail_session(monkeypatch, "commit")

    response = await upload(media_app.alice, ms.png())

    assert response.status_code == 503
    assert len(rows()) == 1
    assert len(media_app.stored_files()) == 2  # an orphan: never a row without its file

    report = await _cleanup(media_app)

    assert report.orphans_removed == 1
    [path] = media_app.stored_files()
    assert kept["id"] in path.parts


async def test_a_failed_file_deletion_still_deletes_the_row(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = (await upload(media_app.alice, ms.png())).json()

    def failing(self: LocalStorage, key: object) -> bool:
        raise StorageError("delete", "EIO")

    monkeypatch.setattr(LocalStorage, "delete", failing)
    client = media_app.alice.client
    response = await client.delete(f"{MEDIA}/{created['id']}", headers=csrf_headers(client))
    monkeypatch.undo()

    assert response.status_code == 204
    assert rows() == []
    assert len(media_app.stored_files()) == 1
    assert (await _cleanup(media_app)).orphans_removed == 1
    assert media_app.stored_files() == []


async def test_cleanup_leaves_recent_objects_and_objects_with_rows(media_app: MediaApp) -> None:
    await upload(media_app.alice, ms.png())
    orphan = media_app.root / "workspaces" / media_app.alice.workspace_id / "media"
    orphan = orphan / "0192f0c1-0000-7000-8000-0000000000ff" / "original.png"
    orphan.parent.mkdir(mode=0o700)
    orphan.write_bytes(b"orphan")

    recent = await remove_orphaned_media(
        media_app.app.state.resources.session_factory, media_app.app.state.media.storage
    )
    assert recent.orphans_removed == 0  # younger than an hour: could be an upload in progress

    later = await _cleanup(media_app)
    assert later.orphans_removed == 1
    assert len(media_app.stored_files()) == 1
    assert len(rows()) == 1


async def test_uploads_work_on_storage_without_hard_links(
    media_app: MediaApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Azure Files over SMB: linkat fails with ENOTSUP; the upload still stores the whole file."""

    def unsupported(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(os, "link", unsupported)
    image = ms.png()
    response = await upload(media_app.alice, image)
    assert response.status_code == 201, response.text
    assert len(rows()) == 1
    (stored,) = media_app.stored_files()
    assert stored.stat().st_size > 0
    assert list((media_app.root / ".tmp").iterdir()) == []


async def test_an_empty_claim_left_by_a_killed_write_is_never_listed_and_is_cleaned_up(
    media_app: MediaApp,
) -> None:
    """A process killed between claiming a key and renaming the data over it leaves an empty
    file under a key that no row points to: invisible to users, removed by the clean-up."""
    claim = media_app.root / "workspaces" / media_app.alice.workspace_id / "media"
    claim = claim / "0192f0c1-0000-7000-8000-0000000000ee" / "original.png"
    claim.parent.mkdir(mode=0o700, parents=True)
    claim.touch(mode=0o600)

    listed = await media_app.alice.client.get(MEDIA)
    assert listed.status_code == 200 and listed.json()["items"] == []
    assert (await _cleanup(media_app)).orphans_removed == 1
    assert not claim.exists()


async def _cleanup(media_app: MediaApp) -> Any:
    return await remove_orphaned_media(
        media_app.app.state.resources.session_factory,
        media_app.app.state.media.storage,
        now=datetime.now(UTC) + timedelta(hours=2),
    )


# ── logs ──────────────────────────────────────────────────────


async def test_logs_never_contain_file_names_or_image_content(
    media_app_factory: MediaAppFactory, json_logs: LogReader
) -> None:
    name = "VIQ-PRIVATE-FILE-NAME.jpg"
    async with media_app_factory(**JSON_LOGGING) as running:
        json_logs()
        created = await upload(
            running.alice, ms.jpeg(exif=ms.exif_block(6)), "image/jpeg", name=name
        )
        await upload(
            running.alice,
            ms.jpeg(extra_segments=[ms.jpeg_segment(0xE1, b"Exif\x00\x00XX")]),
            "image/jpeg",
            name=name,
        )
        await upload(running.alice, b"not an image", "image/png", name=name)
        logs = json_logs()

    text = repr(logs)
    assert name not in text
    assert "VIQ-" not in text
    assert "PRIVATE" not in text
    uploaded = [entry for entry in logs if entry["event"] == "media_uploaded"]
    assert uploaded
    assert uploaded[0]["media_id"] == created.json()["id"]
    assert any(entry["event"] == "media_metadata_unreadable" for entry in logs)
