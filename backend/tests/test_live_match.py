"""The private matching path keeps the same camera admission and frame lifetime."""

import json
from types import SimpleNamespace
from uuid import UUID

import pytest

from tests import test_analysis_api
from tests.auth_support import csrf_headers, sql
from tests.conftest import SAME_ORIGIN
from tests.test_recovery_media import sample
from visioniq.ml.catalogue import CLS
from visioniq.modules.analysis import live

analysis_app = test_analysis_api.analysis_app
analysis_app_factory = test_analysis_api.analysis_app_factory
pytestmark = pytest.mark.integration
URL = "/api/v1/live?mode=match&threshold=0.5"


async def test_item_matching_requires_access_valid_frame_and_verified_classifier(
    analysis_app, monkeypatch
):
    client = analysis_app.alice.client
    headers = csrf_headers(client)
    files = {"file": ("sample.jpg", sample(), "image/jpeg")}
    assert (
        await analysis_app.anonymous.post(URL, files=files, headers=SAME_ORIGIN)
    ).status_code == 401
    assert (await client.post(URL, files=files, headers=SAME_ORIGIN)).status_code == 403
    assert (
        await client.post(URL.replace("match", "other"), files=files, headers=headers)
    ).status_code == 422
    seen = []
    monkeypatch.setattr(live, "available", lambda key: seen.append(key) or False)
    assert (await client.post(URL, files=files, headers=headers)).status_code == 409
    assert seen == [CLS]
    monkeypatch.setattr(live, "available", lambda key: key == CLS)
    files = {"file": ("sample.jpg", b"invalid", "image/jpeg")}
    assert (await client.post(URL, files=files, headers=headers)).status_code == 422


async def test_item_matching_is_ephemeral_and_scoped(analysis_app, monkeypatch):
    client = analysis_app.alice.client
    redis = analysis_app.app.state.resources.redis
    monkeypatch.setattr(live, "available", lambda key: key == CLS)
    sent = []

    def publish(task, *, args, queue, retry, expires):
        sent.append((task, args, queue, retry, expires))

    queue = SimpleNamespace(app=SimpleNamespace(send_task=publish))
    monkeypatch.setattr(analysis_app.app.state, "analysis_queue", queue)
    original = redis.getdel
    descriptor = [1.0] + [0.0] * 2047

    async def consume(key):
        token = key.split(":")[1]
        assert (await redis.ttl("frame:" + token)) in range(1, 11)
        assert b"private-marker" not in await original("frame:" + token)
        return json.dumps(dict(embedding=descriptor, pre_ms=1, inference_ms=2, post_ms=1))

    monkeypatch.setattr(redis, "getdel", consume)
    answer = await client.post(
        URL, files={"file": ("frame.jpg", sample(), "image/jpeg")}, headers=csrf_headers(client)
    )
    assert answer.status_code == 200 and answer.json()["embedding"] == descriptor
    assert "no-store" in answer.headers["cache-control"]
    [(task, (token, threshold, mode), name, retry, expires)] = sent
    assert (task, UUID(token).hex, threshold, mode, name, retry, expires) == (
        "visioniq.frame",
        token,
        0.5,
        "match",
        "live",
        False,
        10,
    )
    assert not await redis.exists("frame:" + token, "result:" + token)
    assert sql("SELECT model_key,task FROM run_measurements WHERE source='live'") == [
        (CLS, "item_match")
    ]
    assert sql("SELECT count(*) FROM analysis_jobs") == [(0,)]


async def test_trained_detection_requires_access_and_local_data(analysis_app, monkeypatch):
    client = analysis_app.alice.client
    url = URL.replace("match", "trained")
    files = {"file": ("sample.jpg", sample(), "image/jpeg")}
    assert (
        await analysis_app.anonymous.post(url, files=files, headers=SAME_ORIGIN)
    ).status_code == 401
    assert (await client.post(url, files=files, headers=SAME_ORIGIN)).status_code == 403
    monkeypatch.setattr(live, "available", lambda key: key == live.DET)
    monkeypatch.setattr(live, "installed", lambda: False)
    response = await client.post(url, files=files, headers=csrf_headers(client))
    assert response.status_code == 409 and "training data" in response.text
    monkeypatch.setattr(live, "installed", lambda: True)
    files = {"file": ("broken.jpg", b"bad", "image/jpeg")}
    assert (await client.post(url, files=files, headers=csrf_headers(client))).status_code == 422
