"""Exercise the actual workspace routes, including cross-account write attempts."""

import io
from uuid import UUID

import pytest
from PIL import Image

from tests import test_analysis_api
from tests.auth_support import csrf_headers, sql

analysis_app = test_analysis_api.analysis_app
analysis_app_factory = test_analysis_api.analysis_app_factory

pytestmark = pytest.mark.integration
API = "/api/v1"


async def test_job_lifecycle_and_boundaries(analysis_app):
    a = analysis_app.alice
    b = analysis_app.bob
    path = f"{API}/media/images/{a.media_id}/analyze"
    params = dict(task="anomaly", model_name="global-contrast", threshold=0.1)
    assert (await a.client.post(path, json=params)).status_code == 403
    assert (
        await b.client.post(path, json=params, headers=csrf_headers(b.client))
    ).status_code == 404
    r = await a.client.post(path, json=params, headers=csrf_headers(a.client))
    assert r.status_code == 202
    jid = r.json()["id"]
    job = f"{API}/jobs/{jid}"
    for op in ["cancel", "retry"]:
        resp = await b.client.post(f"{job}/{op}", headers=csrf_headers(b.client))
        assert resp.status_code == 404
    assert analysis_app.runner().run(UUID(jid)) == "succeeded"
    assert analysis_app.runner().run(UUID(jid)) == "not_claimed"
    assert (await a.client.get(job)).json()["progress"] == 100
    data = await a.client.get(job + "/annotated")
    assert data.status_code == 200 and "no-store" in data.headers["cache-control"]
    assert Image.open(io.BytesIO(data.content)).format == "PNG"
    for suffix in ["", "/annotated"]:
        assert (await b.client.get(job + suffix)).status_code == 404
    assert (await b.client.get(API + "/jobs")).json() == []
    assert (await b.client.get(API + "/dashboard")).json()["jobs_total"] == 0
    assert (await a.client.post(job + "/retry", headers=csrf_headers(a.client))).status_code == 409


async def test_benchmark_transaction(analysis_app):
    a = analysis_app.alice
    path = f"{API}/media/images/{a.media_id}/analyze"
    params = dict(task="benchmark", model_name="global-contrast", iterations=20, warmup=2)
    for extra in [dict(iterations=51), dict(compare="resnet50"), dict(compare="global-contrast")]:
        r = await a.client.post(path, json=params | extra, headers=csrf_headers(a.client))
        assert r.status_code in {400, 422}
    assert not sql("SELECT id FROM analysis_jobs")
    r = await a.client.post(path, json=params, headers=csrf_headers(a.client))
    assert r.status_code == 202
    jid = r.json()["id"]
    assert analysis_app.runner().run(UUID(jid)) == "succeeded"
    resp = await a.client.get(f"{API}/jobs/{jid}")
    run = resp.json()["result"]["runs"][0]
    assert len(run["samples"]) == 20
    assert run["p95_ms"] >= run["median_ms"] > 0
    assert sql("SELECT count(*) FROM performance_measurements") == [(20,)]


async def test_sampled_clip_access_and_validation(analysis_app):
    a = analysis_app.alice.client
    b = analysis_app.bob.client

    def sample(size):
        buffer = io.BytesIO()
        Image.new("RGB", size, "blue").save(buffer, "JPEG")
        return buffer.getvalue()

    async def upload(times, size=(64, 48)):
        files = [
            ("frames", ("a.jpg", sample((64, 48)), "image/jpeg")),
            ("frames", ("b.jpg", sample(size), "image/jpeg")),
        ]
        return await a.post(
            API + "/media/videos",
            files=files,
            headers=csrf_headers(a),
            data=dict(duration="2", filename="clip.webm", times=times),
        )

    for times in [["1", "0"], ["0", "2"], ["nan", "1"], ["0", "0"], ["0"]]:
        assert (await upload(times)).status_code == 422
    assert (await upload(["0", "1"], (32, 32))).status_code == 422
    uploaded = await upload(["0", "1"])
    assert uploaded.status_code == 201
    mid = uploaded.json()["id"]
    assert (await upload(["0", "1"])).json()["id"] == mid
    frame = f"{API}/media/{mid}/frames/"
    assert (await a.get(frame + "0")).headers["content-type"] == "image/jpeg"
    assert (await a.get(frame + "2")).status_code == 404
    assert (await b.get(frame + "0")).status_code == 404
    assert (await b.delete(f"{API}/media/images/{mid}", headers=csrf_headers(b))).status_code == 404
    assert (await a.delete(f"{API}/media/images/{mid}", headers=csrf_headers(a))).status_code == 204
    assert (await a.get(frame + "0")).status_code == 404
