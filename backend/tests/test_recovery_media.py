"""Regression tests for the active camera, model and sampled-video interfaces."""

import io
import json
import zipfile
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from PIL import Image

from tests import test_analysis_api
from tests.auth_support import csrf_headers, sql
from tests.conftest import SAME_ORIGIN
from visioniq.ml import catalogue
from visioniq.modules.analysis import live

analysis_app = test_analysis_api.analysis_app
analysis_app_factory = test_analysis_api.analysis_app_factory
pytestmark = pytest.mark.integration
ROOT = "/api/v1"


def sample(size=(96, 64)):
    f = io.BytesIO()
    Image.new("RGB", size, "blue").save(f, "JPEG", comment=b"private-marker")
    return f.getvalue()


async def test_sampled_clip_metadata_deduplication_and_timing(analysis_app):
    client = analysis_app.alice.client

    async def upload(duration):
        return await client.post(
            ROOT + "/media/videos",
            headers=csrf_headers(client),
            files=[("frames", ("x.jpg", sample(), "image/jpeg"))],
            data=dict(duration=str(duration), filename="clip.webm", times="0"),
        )

    original = await upload(1)
    assert original.status_code == 201
    mid = original.json()["id"]
    assert (await upload(1)).json()["id"] == mid
    different = await upload(2)
    assert different.json()["duration"] == 2
    assert different.json()["id"] != mid
    videos = (await client.get(ROOT + "/media/images?video=true")).json()
    assert {v["id"] for v in videos} == {mid, different.json()["id"]}
    assert all(v["duration"] is None for v in (await client.get(ROOT + "/media/images")).json())
    source = await client.get(ROOT + "/media/" + mid + "/source")
    assert source.headers["content-type"] == "application/zip"
    assert b"private-marker" in sample() and b"private-marker" not in source.content
    with zipfile.ZipFile(io.BytesIO(source.content)) as z:
        assert len(z.namelist()) == 1 and float(z.namelist()[0]) == 0
        assert Image.open(io.BytesIO(z.read(z.namelist()[0]))).size == (96, 64)
    assert (
        await analysis_app.bob.client.get(ROOT + "/media/" + mid + "/source")
    ).status_code == 404


async def test_sample_limits_and_invalid_inputs(analysis_app):
    client = analysis_app.alice.client
    for data, duration, status in [
        (b"garbage", 1, 422),
        (sample((1200, 700)), 1, 413),
        (sample(), 61, 422),
        (sample(), 0, 422),
        (bytes(1024**2 + 1), 1, 422),
    ]:
        r = await client.post(
            ROOT + "/media/videos",
            headers=csrf_headers(client),
            files=[("frames", ("x.jpg", data, "image/jpeg"))],
            data=dict(duration=str(duration), filename="x", times="0"),
        )
        assert r.status_code == status
    assert sql("SELECT count(*) FROM media_assets WHERE duration IS NOT NULL") == [(0,)]


async def test_camera_admission_and_invalid_input(analysis_app, monkeypatch):
    client = analysis_app.alice.client
    url = ROOT + "/live?threshold=0.5"
    frame = {"file": ("a.jpg", sample(), "image/jpeg")}
    assert (
        await analysis_app.anonymous.post(url, files=frame, headers=SAME_ORIGIN)
    ).status_code == 401
    assert (await client.post(url, files=frame, headers=SAME_ORIGIN)).status_code == 403
    foreign = {**csrf_headers(client), "Origin": "https://untrusted.invalid"}
    assert (await client.post(url, files=frame, headers=foreign)).status_code == 403
    monkeypatch.setattr(live, "available", lambda k: False)
    assert (await client.post(url, files=frame, headers=csrf_headers(client))).status_code == 409
    monkeypatch.setattr(live, "available", lambda k: True)
    for value in ("-1", "1.1", "nan"):
        r = await client.post(
            ROOT + "/live?threshold=" + value, files=frame, headers=csrf_headers(client)
        )
        assert r.status_code == 422
    for blob, status in [(b"corrupt", 422), (sample((640, 481)), 413)]:
        r = await client.post(
            url, files={"file": ("x.jpg", blob, "image/jpeg")}, headers=csrf_headers(client)
        )
        assert r.status_code == status


async def test_camera_lease_refuses_overlap_and_cleans_failed_publication(
    analysis_app, monkeypatch
):
    client = analysis_app.alice.client
    redis = analysis_app.app.state.resources.redis
    uid = (await client.get(ROOT + "/auth/me")).json()["user"]["id"]
    key = "live:" + uid

    async def capture():
        return await client.post(
            ROOT + "/live?threshold=0.55",
            headers=csrf_headers(client),
            files={"file": ("a.jpg", sample(), "image/jpeg")},
        )

    monkeypatch.setattr(live, "available", lambda k: True)
    async with redis.lock(key, timeout=10):
        assert (await capture()).status_code == 429
    sent = []

    def reject(task, *, args, queue, retry, expires):
        sent.append((task, args, queue, retry, expires))
        raise ConnectionError("broker unavailable")

    queue = SimpleNamespace(app=SimpleNamespace(send_task=reject))
    monkeypatch.setattr(analysis_app.app.state, "analysis_queue", queue)
    response = await capture()
    assert response.status_code == 503 and "broker unavailable" not in response.text
    [(task, (token, threshold), name, retry, expires)] = sent
    assert (task, threshold, name, retry, expires) == ("visioniq.frame", 0.55, "live", False, 10)
    assert UUID(token).hex == token
    assert not await redis.exists("frame:" + token, "result:" + token, key)
    ttl = await redis.ttl(key + ":budget")
    assert 0 < ttl <= 5


async def test_catalogue_checks_scope_worker_versions_and_integrity(
    analysis_app, tmp_path, monkeypatch
):
    client = analysis_app.alice.client
    path = ROOT + "/models"
    assert (await analysis_app.anonymous.get(path)).status_code == 401
    monkeypatch.setenv("VISIONIQ_MODEL_CACHE", str(tmp_path))
    p = catalogue.checkpoint(catalogue.CLS)
    p.parent.mkdir(parents=True)
    p.write_bytes(b"invalid model")
    assert not catalogue.available(catalogue.CLS)
    assert not catalogue.available("resnet50-flip")
    settings = analysis_app.app.state.resources
    lease = "test:runtime:" + uuid4().hex
    original = settings.redis.get

    async def read(key, *args, **kwargs):
        return await original(
            lease if key == "visioniq:inference-runtime" else key, *args, **kwargs
        )

    monkeypatch.setattr(settings.redis, "get", read)

    async def cards():
        r = await client.get(path)
        assert r.status_code == 200
        return {row["id"]: row for row in r.json()}

    offline = await cards()
    assert set(offline) == set(catalogue.TASKS)
    assert not any(row["available"] for row in offline.values())
    runtime = dict(pillow="12", numpy="2", torch="2.9.1+cpu", torchvision="0.24.1")
    await settings.redis.set(lease, json.dumps(runtime), ex=10)
    live_cards = await cards()
    assert live_cards["local-contrast"]["available"]
    assert live_cards["rgb-kmeans-4"]["available"]
    assert not live_cards[catalogue.DET]["available"]
    assert not live_cards[catalogue.CLS]["weights_cached"]
    assert live_cards["resnet50-flip"]["weights"] == live_cards[catalogue.CLS]["weights"]
    monkeypatch.setattr(live, "available", lambda k: True)
    assert (await cards())[catalogue.CLS]["available"]
    await settings.redis.set(lease, json.dumps(runtime | {"torchvision": "0.1"}), ex=10)
    assert not (await cards())[catalogue.CLS]["available"]
