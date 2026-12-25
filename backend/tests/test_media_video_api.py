"""Video uploads over HTTP (Video Lab): validation, metadata removal, streaming with ``Range``,
filters and video analysis submission. Uses generated ISO BMFF tables without encoded frames."""

import uuid
from pathlib import Path

import httpx
import pytest

from tests import analysis_api_support as support
from tests.analysis_api_support import AnalysisApp, Factory, error, worker_report
from tests.auth_support import csrf_headers
from tests.test_media_videos import MP4, container_fixture
from visioniq.ml.catalogue import DET

pytestmark = pytest.mark.integration

analysis_app = support.analysis_app
analysis_app_factory = support.analysis_app_factory
MOV = container_fixture(128, 72, audio=False, brand=b"qt  ", fps=8)
PRIVATE = (b"private-comment-should-be-removed", b"VisionIQ synthetic test clip", b"+37.3349")


def _box(data: bytes, kind: bytes) -> bytes:
    """A top-level ISO-BMFF box (header and payload)."""
    offset = 0
    while offset + 8 <= len(data):
        size = int.from_bytes(data[offset : offset + 4], "big")
        if size == 1:
            size = int.from_bytes(data[offset + 8 : offset + 16], "big")
        if data[offset + 4 : offset + 8] == kind:
            return data[offset : offset + size]
        offset += size
    raise AssertionError(f"no {kind!r} box")


async def upload(
    client: httpx.AsyncClient, data: bytes, content_type: str, name: str = "clip.mp4"
) -> httpx.Response:
    return await client.post(
        "/api/v1/media/containers",
        content=data,
        headers={
            **csrf_headers(client),
            "Content-Type": content_type,
            "Content-Disposition": f'attachment; filename="{name}"',
        },
    )


async def test_an_mp4_is_inspected_and_its_metadata_removed(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    assert PRIVATE[0] in MP4
    assert PRIVATE[1] in MP4

    response = await upload(client, MP4, "video/mp4", "holiday clip.mp4")
    assert response.status_code == 201, response.text
    item = response.json()
    assert item["kind"] == "video"
    assert item["content_type"] == "video/mp4"
    assert item["display_name"] == "holiday clip.mp4"
    assert (item["width"], item["height"]) == (160, 96)
    video = item["video"]
    assert video["codec"] == "mpeg4"
    assert video["has_audio"] is True
    assert video["frame_rate"] == pytest.approx(10.0, abs=0.01)
    assert video["frame_count"] == 20
    assert abs(video["duration_ms"] - 2000) <= 150
    assert response.headers["location"].endswith(item["id"])

    stored = await client.get(f"/api/v1/media/{item['id']}/content")
    assert stored.status_code == 200
    assert stored.headers["content-type"] == "video/mp4"
    assert stored.headers["accept-ranges"] == "bytes"
    # Neutralised in place: same length (box offsets unchanged), no metadata text left.
    assert len(stored.content) == len(MP4)
    for text in PRIVATE:
        assert text not in stored.content
    # Only the metadata boxes changed: the encoded media (the mdat box) is byte-identical.
    assert _box(stored.content, b"mdat") == _box(MP4, b"mdat")


async def test_a_quicktime_movie_without_audio(analysis_app: AnalysisApp) -> None:
    response = await upload(analysis_app.alice.client, MOV, "video/quicktime", "clip.mov")
    assert response.status_code == 201, response.text
    item = response.json()
    assert item["content_type"] == "video/quicktime"
    assert (item["width"], item["height"]) == (128, 72)
    assert item["video"]["has_audio"] is False
    assert item["video"]["frame_rate"] == pytest.approx(8.0, abs=0.01)
    content = (await analysis_app.alice.client.get(f"/api/v1/media/{item['id']}/content")).content
    for text in PRIVATE:
        assert text not in content


async def test_the_same_video_twice_is_stored_once(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    first = await upload(client, MP4, "video/mp4")
    second = await upload(client, MP4, "video/mp4", "again.mp4")
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json()["id"] == second.json()["id"]
    # Another workspace gets its own copy.
    other = await upload(analysis_app.bob.client, MP4, "video/mp4")
    assert other.status_code == 201
    assert other.json()["id"] != first.json()["id"]


async def test_ranges_let_a_player_seek(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    media_id = (await upload(client, MP4, "video/mp4")).json()["id"]
    url = f"/api/v1/media/{media_id}/content"
    assert (await client.get(f"/api/v1/media/{media_id}/frames/0")).status_code == 404
    assert (
        await analysis_app.bob.client.get(url, headers={"Range": "bytes=0-9"})
    ).status_code == 404
    size = len(MP4)

    first = await client.get(url, headers={"Range": "bytes=0-99"})
    assert first.status_code == 206
    assert first.headers["content-range"] == f"bytes 0-99/{size}"
    assert first.headers["content-length"] == "100"
    assert first.content == MP4[:100]

    tail = await client.get(url, headers={"Range": "bytes=-50"})
    assert tail.status_code == 206
    assert tail.headers["content-range"] == f"bytes {size - 50}-{size - 1}/{size}"

    beyond = await client.get(url, headers={"Range": f"bytes={size}-"})
    assert beyond.status_code == 416
    assert beyond.headers["content-range"] == f"bytes */{size}"

    download = await client.get(url, params={"download": "true"})
    assert download.headers["content-disposition"].startswith("attachment;")


@pytest.mark.parametrize(
    ("data", "content_type", "code"),
    [
        (b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200, "video/mp4", "video_invalid"),
        (b"not a video at all, just text" * 10, "video/mp4", "video_invalid"),
    ],
)
async def test_broken_videos_are_refused(
    analysis_app: AnalysisApp, data: bytes, content_type: str, code: str
) -> None:
    response = await upload(analysis_app.alice.client, data, content_type)
    assert response.status_code == 422
    assert error(response)["code"] == code
    listed = (await analysis_app.alice.client.get("/api/v1/media", params={"kind": "video"})).json()
    assert listed["items"] == []


async def test_the_video_size_limit(analysis_app_factory: Factory) -> None:
    async with analysis_app_factory(max_video_bytes=len(MP4) - 1) as app:
        response = await upload(app.alice.client, MP4, "video/mp4")
        assert response.status_code == 413
        assert error(response)["code"] == "payload_too_large"


async def test_media_can_be_filtered_by_kind(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    video_id = (await upload(client, MP4, "video/mp4")).json()["id"]

    async def ids(**params: str) -> list[str]:
        return [i["id"] for i in (await client.get("/api/v1/media", params=params)).json()["items"]]

    assert await ids(kind="video") == [video_id]
    assert await ids(kind="image") == [analysis_app.alice.media_id]
    assert await ids() == [video_id, analysis_app.alice.media_id]
    assert await ids(q="CLIP") == [video_id]
    # Previews exist for images only; a browser shows a video's own first frame.
    assert (await client.get(f"/api/v1/media/{video_id}/thumbnail")).status_code == 404
    thumbnail = await client.get(f"/api/v1/media/{analysis_app.alice.media_id}/thumbnail")
    assert thumbnail.headers["content-type"] == "image/webp"


async def test_a_video_analysis_is_queued_on_the_long_queue(analysis_app: AnalysisApp) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import NullPool

    from tests.conftest import TEST_DATABASE_URL
    from tests.test_recovery_media import sample
    from visioniq.worker.dispatch import dispatch

    client = analysis_app.alice.client
    uploaded = await client.post(
        "/api/v1/media/videos",
        headers=csrf_headers(client),
        files=[("frames", ("x.jpg", sample(), "image/jpeg"))],
        data=dict(duration="1", filename="clip.mp4", times="0"),
    )
    assert uploaded.status_code == 201
    video_id = uploaded.json()["id"]

    async def analyze(mid: str, task: str) -> httpx.Response:
        return await client.post(
            f"/api/v1/media/images/{mid}/analyze",
            headers=csrf_headers(client),
            json=dict(task=task, model_name=DET),
        )

    with worker_report({DET: {"weights": "verified"}}):
        response = await analyze(video_id, "tracking")
        assert response.status_code == 202, response.text
        job_id = uuid.UUID(response.json()["id"])
        engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
        assert dispatch(sessionmaker(engine), analysis_app.queue) == 1
        assert analysis_app.queue.long_sent == [job_id]
        assert not analysis_app.queue.sent
        image_task = await analyze(video_id, "detection")
        assert (
            image_task.status_code == 400 and error(image_task)["message"] == "Incompatible input"
        )
        raw = (await upload(client, MP4, "video/mp4")).json()["id"]
        assert (await analyze(raw, "tracking")).status_code == 422


async def test_deleting_a_video_removes_its_file(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    video_id = (await upload(client, MP4, "video/mp4")).json()["id"]
    deleted = await client.delete(f"/api/v1/media/{video_id}", headers=csrf_headers(client))
    assert deleted.status_code == 204
    assert (await client.get(f"/api/v1/media/{video_id}/content")).status_code == 404
    media_root = Path(analysis_app.app.state.settings.media_root)
    workspace = analysis_app.alice.workspace_id
    assert not (media_root / "workspaces" / workspace / "media" / video_id).exists()
