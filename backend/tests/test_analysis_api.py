"""``/api/v1/analyses`` against the real app (visioniq_test, Redis DB 15, a temporary media root),
with two users. The broker is replaced by a recording queue at the API's boundary
(``app.state.analysis_queue``); the real broker is exercised in test_analysis_celery.py.
"""

import asyncio
import uuid
from typing import Any

import pytest
from redis.asyncio import Redis

from tests.analysis_api_support import ANALYSES as ANALYSES
from tests.analysis_api_support import AnalysisApp as AnalysisApp
from tests.analysis_api_support import Factory as Factory
from tests.analysis_api_support import Member as Member
from tests.analysis_api_support import RecordingQueue as RecordingQueue
from tests.analysis_api_support import analysis_app as analysis_app
from tests.analysis_api_support import analysis_app_factory as analysis_app_factory
from tests.analysis_api_support import error as error
from tests.analysis_api_support import submit as submit
from tests.auth_support import csrf_headers, sql
from tests.conftest import SAME_ORIGIN
from visioniq.modules.analysis import service as analysis_service
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY

pytestmark = pytest.mark.integration


def job_rows() -> list[Any]:
    return sql(
        "SELECT id::text, status, error_code, workspace_id::text FROM analysis_jobs "
        "ORDER BY created_at"
    )


# ── submission ────────────────────────────────────────────────


async def test_a_submission_is_queued_and_sends_only_its_id(analysis_app: AnalysisApp) -> None:
    response = await submit(analysis_app.alice, params={"confidence": 0.4})

    assert response.status_code == 202
    body = response.json()
    assert response.headers["location"] == f"{ANALYSES}/{body['id']}"
    assert response.headers["cache-control"] == "no-store"
    assert body["status"] == "queued"
    assert body["media_id"] == analysis_app.alice.media_id
    assert (body["model_key"], body["task"], body["params"]) == (
        FAKE_MODEL_KEY,
        "detection",
        {"confidence": 0.4},
    )
    assert (body["error_code"], body["started_at"], body["finished_at"]) == (None, None, None)
    assert analysis_app.queue.sent == [uuid.UUID(body["id"])]  # the whole message: the job ID
    assert job_rows() == [(body["id"], "queued", None, analysis_app.alice.workspace_id)]


async def test_default_parameters_are_stored(analysis_app: AnalysisApp) -> None:
    response = await submit(analysis_app.alice)
    assert response.json()["params"] == {"confidence": 0.5}


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"media_id": str(uuid.uuid4())}, 404, "not_found"),
        ({"media_id": "not-a-uuid"}, 422, "validation_error"),
        ({"task": "segmentation"}, 422, "validation_error"),
        ({"model_key": "detect-rfdetr-nano-coco"}, 422, "model_not_available"),
        ({"model_key": "x" * 65}, 422, "validation_error"),
        ({"params": {"confidence": 1.5}}, 422, "validation_error"),
        ({"params": {"confidence": 0.5, "iou": 0.3}}, 422, "validation_error"),
        ({"workspace_id": str(uuid.uuid4())}, 422, "validation_error"),
        ({"status": "succeeded"}, 422, "validation_error"),
    ],
)
async def test_invalid_submissions_are_refused_and_nothing_is_queued(
    analysis_app: AnalysisApp, body: dict[str, Any], status: int, code: str
) -> None:
    response = await submit(analysis_app.alice, **body)

    assert response.status_code == status
    assert error(response)["code"] == code
    assert analysis_app.queue.sent == []
    assert job_rows() == []


async def test_another_workspaces_media_cannot_be_analysed(analysis_app: AnalysisApp) -> None:
    response = await submit(analysis_app.alice, media_id=analysis_app.bob.media_id)

    assert response.status_code == 404
    assert error(response)["code"] == "not_found"
    assert job_rows() == []


async def test_without_the_fake_detector_no_model_is_available(
    analysis_app_factory: Factory,
) -> None:
    async with analysis_app_factory(analysis_fake_detector_enabled=False) as running:
        response = await submit(running.alice)

    assert response.status_code == 422
    assert error(response)["code"] == "model_not_available"


# ── the per-workspace limit ───────────────────────────────────


async def test_a_third_unfinished_job_is_refused(analysis_app: AnalysisApp) -> None:
    first, second = await submit(analysis_app.alice), await submit(analysis_app.alice)
    third = await submit(analysis_app.alice)

    assert (first.status_code, second.status_code) == (202, 202)
    assert third.status_code == 429
    assert error(third) == {
        "code": "active_job_limit",
        "message": "This workspace already has the maximum number of unfinished analyses.",
        "details": None,
    }
    assert "retry-after" not in third.headers
    assert (await submit(analysis_app.bob)).status_code == 202  # per workspace

    client = analysis_app.alice.client
    cancelled = await client.post(
        f"{ANALYSES}/{first.json()['id']}/cancel", headers=csrf_headers(client)
    )
    assert cancelled.status_code == 202
    assert (await submit(analysis_app.alice)).status_code == 202  # a slot is free again


async def test_concurrent_submissions_never_exceed_the_limit(analysis_app: AnalysisApp) -> None:
    responses = await asyncio.gather(*(submit(analysis_app.alice) for _ in range(10)))

    assert sorted(r.status_code for r in responses) == [202, 202] + [429] * 8
    assert len(job_rows()) == 2
    assert len(analysis_app.queue.sent) == 2


async def test_the_limit_is_configurable(analysis_app_factory: Factory) -> None:
    async with analysis_app_factory(max_active_jobs_per_workspace=1) as running:
        assert (await submit(running.alice)).status_code == 202
        assert (await submit(running.alice)).status_code == 429


# ── the queue ─────────────────────────────────────────────────


async def test_a_queue_failure_fails_the_job_and_answers_503(analysis_app: AnalysisApp) -> None:
    analysis_app.queue.fail = True

    response = await submit(analysis_app.alice)

    assert response.status_code == 503
    assert error(response)["code"] == "service_unavailable"
    [(_, status, error_code, _)] = job_rows()
    assert (status, error_code) == ("failed", "queue_unavailable")
    analysis_app.queue.fail = False
    assert (await submit(analysis_app.alice)).status_code == 202  # a failed job frees its slot
    assert (await submit(analysis_app.alice)).status_code == 202


async def test_a_queue_that_hangs_is_given_up_on(
    analysis_app: AnalysisApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analysis_service, "SEND_TIMEOUT_S", 0.2)
    analysis_app.queue.delay_s = 1.0

    response = await submit(analysis_app.alice)

    assert response.status_code == 503
    assert [row[1:3] for row in job_rows()] == [("failed", "queue_unavailable")]


# ── reading ───────────────────────────────────────────────────


async def test_an_analysis_can_be_read_and_its_detections_paged(analysis_app: AnalysisApp) -> None:
    created = (await submit(analysis_app.alice, params={"confidence": 0.2})).json()
    assert analysis_app.runner().run(uuid.UUID(created["id"])) == "succeeded"
    client = analysis_app.alice.client

    job = (await client.get(f"{ANALYSES}/{created['id']}")).json()
    assert job["status"] == "succeeded"
    assert job["summary"]["detections"] == 3
    assert set(job["timings"]) == {
        "decode_ms",
        "preprocess_ms",
        "inference_ms",
        "postprocess_ms",
        "total_ms",
    }

    first = (await client.get(f"{ANALYSES}/{created['id']}/detections", params={"limit": 2})).json()
    second = (
        await client.get(
            f"{ANALYSES}/{created['id']}/detections",
            params={"limit": 2, "cursor": first["next_cursor"]},
        )
    ).json()
    names = [d["class_name"] for d in first["items"] + second["items"]]
    assert names == ["person", "car", "dog"]
    assert [d["ordinal"] for d in first["items"] + second["items"]] == [0, 1, 2]
    assert second["next_cursor"] is None
    bad = await client.get(f"{ANALYSES}/{created['id']}/detections", params={"cursor": "nope"})
    assert bad.status_code == 422


async def test_a_queued_analysis_has_no_detections_yet(analysis_app: AnalysisApp) -> None:
    created = (await submit(analysis_app.alice)).json()
    page = await analysis_app.alice.client.get(f"{ANALYSES}/{created['id']}/detections")
    assert page.json() == {"items": [], "next_cursor": None}


async def test_the_list_is_newest_first_filtered_and_paged(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    ids = []
    for _ in range(3):
        created = (await submit(analysis_app.alice)).json()
        ids.append(created["id"])
        await client.post(f"{ANALYSES}/{created['id']}/cancel", headers=csrf_headers(client))
    await submit(analysis_app.bob)

    seen, cursor = [], None
    while True:
        params: dict[str, Any] = {"limit": 2, **({"cursor": cursor} if cursor else {})}
        page = (await client.get(ANALYSES, params=params)).json()
        seen += [item["id"] for item in page["items"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == ids[::-1]
    cancelled = (await client.get(ANALYSES, params={"status": "cancelled"})).json()["items"]
    assert len(cancelled) == 3
    assert (await client.get(ANALYSES, params={"status": "queued"})).json()["items"] == []
    assert (await client.get(ANALYSES, params={"status": "exploded"})).status_code == 422


# ── cancellation ──────────────────────────────────────────────


async def test_cancellation_follows_the_state_machine(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    queued = (await submit(analysis_app.alice)).json()
    cancel = await client.post(f"{ANALYSES}/{queued['id']}/cancel", headers=csrf_headers(client))
    assert cancel.status_code == 202
    assert cancel.json()["status"] == "cancelled"
    again = await client.post(f"{ANALYSES}/{queued['id']}/cancel", headers=csrf_headers(client))
    assert again.status_code == 409

    running = (await submit(analysis_app.alice)).json()
    sql(
        "UPDATE analysis_jobs SET status = 'running', claim_token = gen_random_uuid(), "
        "started_at = now(), heartbeat_at = now(), deadline_at = now() + interval '1 minute' "
        "WHERE id = :j",
        j=running["id"],
    )
    first = await client.post(f"{ANALYSES}/{running['id']}/cancel", headers=csrf_headers(client))
    second = await client.post(f"{ANALYSES}/{running['id']}/cancel", headers=csrf_headers(client))
    assert (first.status_code, first.json()["status"]) == (202, "cancelling")
    assert (second.status_code, second.json()["status"]) == (202, "cancelling")


# ── isolation, authentication, CSRF, limits ───────────────────


async def test_another_workspaces_analysis_is_not_found(analysis_app: AnalysisApp) -> None:
    created = (await submit(analysis_app.alice)).json()
    bob = analysis_app.bob.client
    unknown = str(uuid.uuid4())

    responses = [
        await bob.get(f"{ANALYSES}/{created['id']}"),
        await bob.get(f"{ANALYSES}/{unknown}"),
        await bob.get(f"{ANALYSES}/{created['id']}/detections"),
        await bob.post(f"{ANALYSES}/{created['id']}/cancel", headers=csrf_headers(bob)),
        await bob.get(f"{ANALYSES}/not-a-uuid"),
    ]
    assert [r.status_code for r in responses] == [404] * 5
    assert len({str(error(r)) for r in responses}) == 1  # identical: no existence oracle
    assert (await bob.get(ANALYSES)).json()["items"] == []
    assert [row[1] for row in job_rows()] == ["queued"]  # Bob's cancel changed nothing


async def test_without_a_session_every_route_is_401(analysis_app: AnalysisApp) -> None:
    created = (await submit(analysis_app.alice)).json()
    anonymous = analysis_app.anonymous
    body = {
        "media_id": analysis_app.alice.media_id,
        "task": "detection",
        "model_key": FAKE_MODEL_KEY,
    }

    responses = [
        await anonymous.post(ANALYSES, json=body, headers=SAME_ORIGIN),
        await anonymous.get(ANALYSES),
        await anonymous.get(f"{ANALYSES}/{created['id']}"),
        await anonymous.get(f"{ANALYSES}/{created['id']}/detections"),
        await anonymous.post(f"{ANALYSES}/{created['id']}/cancel", headers=SAME_ORIGIN),
    ]
    assert [r.status_code for r in responses] == [401] * 5
    assert len(job_rows()) == 1


async def test_state_changing_routes_need_the_csrf_token(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    body = {
        "media_id": analysis_app.alice.media_id,
        "task": "detection",
        "model_key": FAKE_MODEL_KEY,
    }
    created = (await submit(analysis_app.alice)).json()

    posted = await client.post(ANALYSES, json=body, headers=SAME_ORIGIN)
    cancelled = await client.post(f"{ANALYSES}/{created['id']}/cancel", headers=SAME_ORIGIN)

    assert (posted.status_code, cancelled.status_code) == (403, 403)
    assert [row[1] for row in job_rows()] == ["queued"]


async def test_request_bodies_are_limited(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    response = await client.post(
        ANALYSES,
        content=b'{"padding": "' + b"x" * (17 * 1024) + b'"}',
        headers={**csrf_headers(client), "Content-Type": "application/json"},
    )
    assert response.status_code == 413


async def test_deleting_media_deletes_its_analyses_and_detections(
    analysis_app: AnalysisApp,
) -> None:
    created = (await submit(analysis_app.alice)).json()
    analysis_app.runner().run(uuid.UUID(created["id"]))
    client = analysis_app.alice.client
    assert sql("SELECT count(*) FROM detections")[0][0] == 2

    deleted = await client.delete(
        f"/api/v1/media/{analysis_app.alice.media_id}", headers=csrf_headers(client)
    )

    assert deleted.status_code == 204
    assert job_rows() == []
    assert sql("SELECT count(*) FROM detections")[0][0] == 0
    assert (await client.get(f"{ANALYSES}/{created['id']}")).status_code == 404


# ── the real broker (Redis DB 15) and a real Celery worker ────


def _broker_cleanup(queue_name: str) -> None:
    import redis

    from tests.conftest import TEST_REDIS_URL, assert_is_test_redis

    assert_is_test_redis(TEST_REDIS_URL)
    client = redis.Redis.from_url(TEST_REDIS_URL)
    try:
        client.delete(
            queue_name,
            f"_kombu.binding.{queue_name}",
            f"_kombu.binding_permanent.{queue_name}",
            "unacked",
            "unacked_index",
            "unacked_mutex",
        )
        # The test worker's remote-control mailbox (start_worker) is tracked in a shared set.
        client.zrem("_kombu.binding_deadlines", "celery.pidbox")
        if not client.zcard("_kombu.binding_deadlines"):
            client.delete("_kombu.binding_deadlines")
    finally:
        client.close()


async def test_the_message_on_the_broker_carries_only_the_job_id(
    analysis_app: AnalysisApp, redis_client: Redis, redis_namespace: str
) -> None:
    import base64
    import json

    from visioniq.modules.analysis.queue import TASK_NAME, CeleryJobQueue

    queue_name = f"{redis_namespace}:analysis"
    producer = CeleryJobQueue(analysis_app.app.state.settings)
    producer.app.conf.task_default_queue = queue_name
    analysis_app.app.state.analysis_queue = producer
    try:
        created = (await submit(analysis_app.alice, params={"confidence": 0.3})).json()
        [raw] = await redis_client.lrange(queue_name, 0, -1)
    finally:
        producer.close()
        _broker_cleanup(queue_name)

    message = json.loads(raw)
    args, kwargs, _embed = json.loads(base64.b64decode(message["body"]))
    assert args == [created["id"]]
    assert kwargs == {}
    assert message["headers"]["task"] == TASK_NAME
    text = raw.decode() if isinstance(raw, bytes) else raw
    for value in (analysis_app.alice.media_id, analysis_app.alice.workspace_id, "0.3", "image"):
        assert value not in text  # nothing but the job ID travels


async def test_end_to_end_through_the_broker_and_a_worker(
    analysis_app: AnalysisApp, redis_client: Redis, redis_namespace: str
) -> None:
    from celery.contrib.testing.worker import start_worker

    from visioniq.modules.analysis.queue import TASK_NAME, CeleryJobQueue
    from visioniq.worker.app import create_celery_app

    settings = analysis_app.app.state.settings
    queue_name = f"{redis_namespace}:analysis"
    producer = CeleryJobQueue(settings)
    producer.app.conf.task_default_queue = queue_name
    analysis_app.app.state.analysis_queue = producer
    worker_app = create_celery_app(settings)  # the production configuration, on Redis DB 15
    worker_app.conf.task_default_queue = queue_name
    runner = analysis_app.runner()

    # shared=False: Celery shares tasks with every app by default, which would add this stand-in
    # to the real worker app too.
    @worker_app.task(name=TASK_NAME, shared=False)
    def run_analysis(job_id: str) -> str:
        return runner.run(uuid.UUID(job_id))

    client = analysis_app.alice.client
    try:
        with start_worker(
            worker_app, pool="solo", concurrency=1, perform_ping_check=False, loglevel="WARNING"
        ):
            created = (await submit(analysis_app.alice)).json()
            job: dict[str, Any] = {}
            for _ in range(200):
                job = (await client.get(f"{ANALYSES}/{created['id']}")).json()
                if job["status"] in ("succeeded", "failed", "cancelled"):
                    break
                await asyncio.sleep(0.05)
    finally:
        producer.close()
        _broker_cleanup(queue_name)

    assert job["status"] == "succeeded"
    assert job["device"] == "cpu"
    detections = (await client.get(f"{ANALYSES}/{created['id']}/detections")).json()["items"]
    assert [d["class_name"] for d in detections] == ["person", "car"]
