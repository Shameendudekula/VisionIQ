"""The API with an on-demand ML runtime (``VISIONIQ_ML_ON_DEMAND``) and the live frame path.

Pins: while the runtime is scaled to zero, jobs are accepted on the strength of its last
capability snapshot (never without one, and never in the default local mode); the Model Lab's
worker list and the runtime status show only real running workers; a wake request is recorded
only in on-demand mode; ``/models`` falls back to the runtime snapshot only in on-demand mode;
a camera frame's result is collected with a blocking wait, not by polling Redis.
"""

# ruff: noqa: F811 - pytest fixtures imported from another module are used as parameters

import json
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from redis import Redis as SyncRedis

from tests import test_analysis_api
from tests.analysis_api_support import AnalysisApp, Factory, worker_report
from tests.auth_support import csrf_headers
from tests.conftest import TEST_REDIS_URL
from tests.test_recovery_media import sample
from visioniq.ml.catalogue import CLS, available
from visioniq.modules.analysis import live
from visioniq.modules.model_catalog.status import SNAPSHOT_PREFIX, ModelReport, WorkerReport
from visioniq.worker.wake import THROTTLE_SUFFIX

analysis_app = test_analysis_api.analysis_app
analysis_app_factory = test_analysis_api.analysis_app_factory
pytestmark = pytest.mark.integration
RUNTIME_SNAPSHOT = "visioniq:inference-runtime:snapshot"


@pytest.fixture
def sync_redis() -> Iterator[SyncRedis]:
    client = SyncRedis.from_url(TEST_REDIS_URL)
    try:
        yield client
    finally:
        client.delete(SNAPSHOT_PREFIX + "jobs", SNAPSHOT_PREFIX + "frame", RUNTIME_SNAPSHOT)
        client.close()


def _snapshot(role: str, models: dict[str, str]) -> str:
    return WorkerReport(
        version=1,
        worker_id="on-demand:" + role,
        role=role,
        device="cpu",
        started_at=0,
        reported_at=0,
        models={k: ModelReport(weights=v) for k, v in models.items()},
    ).model_dump_json()


async def _enqueue(app: AnalysisApp) -> Any:
    member = app.alice
    return await member.client.post(
        f"/api/v1/media/images/{member.media_id}/analyze",
        json={"task": "classification", "model_name": CLS, "top_k": 3},
        headers=csrf_headers(member.client),
    )


needs_classifier = pytest.mark.skipif(
    not available(CLS), reason="needs the verified ResNet-50 checkpoint (VISIONIQ_MODEL_CACHE)"
)


@needs_classifier
@pytest.mark.parametrize(("on_demand", "status"), [(False, 503), (True, 202)])
async def test_a_scaled_to_zero_runtime_accepts_jobs_from_its_snapshot(
    analysis_app_factory: Factory,
    sync_redis: SyncRedis,
    redis_namespace: str,
    on_demand: bool,
    status: int,
) -> None:
    # Local mode never accepts a snapshot; on demand it stands in for the sleeping runtime.
    sync_redis.set(SNAPSHOT_PREFIX + "jobs", _snapshot("jobs", {CLS: "verified"}))
    async with analysis_app_factory(
        ml_on_demand=on_demand, ml_wake_key=redis_namespace + ":wake"
    ) as running:
        response = await _enqueue(running)
        assert response.status_code == status, response.text
        if on_demand:
            assert response.json()["state"] == "queued"
        else:
            assert response.json()["error"]["code"] == "model_offline"


@needs_classifier
async def test_a_snapshot_that_reports_missing_weights_refuses_jobs(
    analysis_app_factory: Factory, sync_redis: SyncRedis, redis_namespace: str
) -> None:
    sync_redis.set(SNAPSHOT_PREFIX + "jobs", _snapshot("jobs", {CLS: "missing"}))
    async with analysis_app_factory(
        ml_on_demand=True, ml_wake_key=redis_namespace + ":wake"
    ) as cloud:
        assert (await _enqueue(cloud)).status_code == 503


async def test_without_any_snapshot_an_on_demand_runtime_refuses_jobs(
    analysis_app_factory: Factory, sync_redis: SyncRedis, redis_namespace: str
) -> None:
    async with analysis_app_factory(
        ml_on_demand=True, ml_wake_key=redis_namespace + ":wake"
    ) as cloud:
        response = await _enqueue(cloud)
        assert response.status_code in (409, 503)  # no checkpoint here, or no capability


async def test_runtime_status_and_wake_in_local_mode(
    analysis_app: AnalysisApp, sync_redis: SyncRedis
) -> None:
    sync_redis.set(SNAPSHOT_PREFIX + "frame", _snapshot("frame", {CLS: "verified"}))
    client = analysis_app.alice.client
    state = (await client.get("/api/v1/runtime")).json()
    assert state == {
        "on_demand": False,
        "paused": False,
        "allowance_used": False,
        "ready": {"jobs": False, "frame": False, "live": False},  # snapshots never count
        "waking": False,
    }
    woken = await client.post("/api/v1/runtime/wake", headers=csrf_headers(client))
    assert woken.status_code == 200 and woken.json()["waking"] is False
    assert not sync_redis.exists("visioniq:ml-wake")  # the default key is never written locally
    assert (await client.post("/api/v1/runtime/wake")).status_code == 403  # CSRF
    assert (await analysis_app.anonymous.get("/api/v1/runtime")).status_code == 401


async def test_runtime_status_and_wake_on_demand(
    analysis_app_factory: Factory, sync_redis: SyncRedis, redis_namespace: str
) -> None:
    key = redis_namespace + ":wake"
    sync_redis.set(SNAPSHOT_PREFIX + "frame", _snapshot("frame", {CLS: "verified"}))
    async with analysis_app_factory(ml_on_demand=True, ml_wake_key=key, ml_idle_s=120) as cloud:
        client = cloud.alice.client
        assert (await client.get("/api/v1/runtime")).json()["waking"] is False
        woken = await client.post("/api/v1/runtime/wake", headers=csrf_headers(client))
        assert woken.json()["on_demand"] is True and woken.json()["waking"] is True
        assert sync_redis.llen(key) == 1 and 0 < sync_redis.ttl(key) <= 120
        with worker_report({CLS: {"weights": "verified"}}, role="frame"):
            ready = (await client.get("/api/v1/runtime")).json()["ready"]
        assert ready == {"jobs": False, "frame": True, "live": False}
        # The frame snapshot exists, but the Model Lab lists only running workers.
        assert (await client.get("/api/v1/system/workers")).json()["workers"] == []
    sync_redis.delete(key, key + THROTTLE_SUFFIX)


@pytest.mark.parametrize("on_demand", [False, True])
async def test_models_fall_back_to_the_runtime_snapshot_only_on_demand(
    analysis_app_factory: Factory, sync_redis: SyncRedis, redis_namespace: str, on_demand: bool
) -> None:
    packages = {"torch": "2.9.1", "torchvision": "0.24.1", "pillow": "13.0.0", "numpy": "2.5.5"}
    sync_redis.set(RUNTIME_SNAPSHOT, json.dumps(packages))
    async with analysis_app_factory(
        ml_on_demand=on_demand, ml_wake_key=redis_namespace + ":wake"
    ) as running:
        rows = (await running.alice.client.get("/api/v1/models")).json()
    segmenter = next(row for row in rows if row["id"] == "rgb-kmeans-4")
    if on_demand:
        assert all(row["packages"] == packages for row in rows)
        assert segmenter["available"] is True
    else:
        assert all(row["packages"] == {} for row in rows)
        assert segmenter["available"] is False


async def test_a_live_frame_result_is_awaited_without_polling(
    analysis_app: AnalysisApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = analysis_app.alice.client
    redis = analysis_app.app.state.resources.redis
    monkeypatch.setattr(live, "available", lambda key: True)
    worker = SyncRedis.from_url(TEST_REDIS_URL)

    def publish(task: str, *, args: list[Any], queue: str, retry: bool, expires: int) -> None:
        token = args[0]

        def answer() -> None:  # what visioniq.worker.live.frame does, 0.4 s later
            time.sleep(0.4)
            assert worker.getdel("frame:" + token)
            result = {"detections": [], "pre_ms": 1, "inference_ms": 2, "post_ms": 1}
            pipe = worker.pipeline(transaction=False)
            pipe.set("result:" + token, json.dumps(result), ex=10)
            pipe.rpush("ready:" + token, "1")
            pipe.expire("ready:" + token, 10)
            pipe.execute()

        threading.Thread(target=answer, daemon=True).start()

    monkeypatch.setattr(
        analysis_app.app.state,
        "analysis_queue",
        SimpleNamespace(app=SimpleNamespace(send_task=publish)),
    )
    calls = {"getdel": 0, "blpop": 0}
    getdel, blpop = redis.getdel, redis.blpop

    async def counting_getdel(*args: Any, **kwargs: Any) -> Any:
        calls["getdel"] += 1
        return await getdel(*args, **kwargs)

    async def counting_blpop(*args: Any, **kwargs: Any) -> Any:
        calls["blpop"] += 1
        return await blpop(*args, **kwargs)

    monkeypatch.setattr(redis, "getdel", counting_getdel)
    monkeypatch.setattr(redis, "blpop", counting_blpop)
    started = time.monotonic()
    response = await client.post(
        "/api/v1/live?threshold=0.5",
        files={"file": ("frame.jpg", sample(), "image/jpeg")},
        headers=csrf_headers(client),
    )
    elapsed = time.monotonic() - started
    worker.close()
    assert response.status_code == 200, response.text
    assert elapsed < 3
    # Previously the result key was polled every 12 ms (about 33 reads for this 0.4 s frame).
    assert calls["getdel"] <= 3 and calls["blpop"] <= 2
    token_keys = await redis.keys("ready:*")
    assert token_keys == []
