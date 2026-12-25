"""``/api/v1/anomaly-profiles`` over HTTP (Anomaly Detection): creating and fitting a profile,
its rules, threshold changes and deletion. Fits estimate thresholds from measured contrast scores.
Availability comes from worker reports in Redis DB 15."""

import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from tests import analysis_api_support as support
from tests import media_support as ms
from tests.analysis_api_support import ANALYSES, AnalysisApp, error, worker_report
from tests.auth_support import csrf_headers, sql
from tests.conftest import TEST_DATABASE_URL
from visioniq.worker.dispatch import dispatch

analysis_app = support.analysis_app
analysis_app_factory = support.analysis_app_factory
pytestmark = pytest.mark.integration

PROFILES = "/api/v1/anomaly-profiles"
MODEL = "local-contrast"
VERIFIED = {MODEL: {"weights": "not_required"}}


async def analyze(member: support.Member, profile_id: str) -> httpx.Response:
    return await member.client.post(
        PROFILES + "/analyze",
        json=dict(profile_id=profile_id, media_id=member.media_id),
        headers=csrf_headers(member.client),
    )


async def _image(client: httpx.AsyncClient, seed: int) -> str:
    response = await client.post(
        "/api/v1/media",
        content=ms.png(size=(64, 48), image=ms.pattern((64, 48)).rotate(seed * 7)),
        headers={**csrf_headers(client), "Content-Type": "image/png"},
    )
    assert response.status_code == 201, response.text
    media_id: str = response.json()["id"]
    return media_id


async def _create(client: httpx.AsyncClient, **body: Any) -> httpx.Response:
    return await client.post(PROFILES, json=body, headers=csrf_headers(client))


async def _references(app: AnalysisApp) -> list[str]:
    return [app.alice.media_id] + [await _image(app.alice.client, i) for i in range(1, 5)]


async def test_without_a_worker_no_profile_is_created(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    response = await _create(client, name="Bolts", media_ids=await _references(analysis_app))
    assert response.status_code == 503
    assert error(response)["code"] == "model_offline"
    assert (await client.get(PROFILES)).json() == {"items": []}


async def test_a_profile_is_created_with_a_queued_fit(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    references = await _references(analysis_app)
    with worker_report(VERIFIED):
        response = await _create(client, name="  Bolts  ", media_ids=references)
    assert response.status_code == 202, response.text
    body = response.json()
    profile, job = body["profile"], body["job"]
    assert profile["name"] == "Bolts"
    assert profile["model_key"] == MODEL
    assert profile["status"] == "building"
    assert profile["image_count"] == 5
    assert profile["threshold"] is None
    assert sorted(profile["image_ids"]) == sorted(references)
    assert profile["latest_fit"]["status"] == "queued"
    assert (job["task"], job["status"], job["profile_id"]) == (
        "anomaly_fit",
        "queued",
        profile["id"],
    )
    assert response.headers["location"] == f"{PROFILES}/{profile['id']}"
    # Fitting is a long task.
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    assert dispatch(sessionmaker(engine), analysis_app.queue) == 1
    assert analysis_app.queue.long_sent == [uuid.UUID(job["id"])]

    listed = (await client.get(PROFILES)).json()["items"]
    assert [p["id"] for p in listed] == [profile["id"]]
    assert listed[0]["image_ids"] is None  # details only on the profile itself
    detail = (await client.get(f"{PROFILES}/{profile['id']}")).json()
    assert detail["analyses"] == 0

    with worker_report(VERIFIED):
        taken = await _create(client, name="Bolts", media_ids=references)
    assert taken.status_code == 409
    assert error(taken)["code"] == "profile_name_taken"

    # Another workspace sees nothing.
    bob = analysis_app.bob.client
    assert (await bob.get(f"{PROFILES}/{profile['id']}")).status_code == 404
    assert (await bob.get(PROFILES)).json() == {"items": []}


@pytest.mark.parametrize("case", ["duplicate", "foreign", "unknown"])
async def test_references_must_be_distinct_workspace_images(
    analysis_app: AnalysisApp, case: str
) -> None:
    alice = analysis_app.alice.media_id
    media_ids = {
        "duplicate": [alice, alice],
        "foreign": [alice, analysis_app.bob.media_id],
        "unknown": [alice, str(uuid.uuid4())],
    }[case] + [await _image(analysis_app.alice.client, i) for i in range(4, 7)]
    with worker_report(VERIFIED):
        response = await _create(analysis_app.alice.client, name="X", media_ids=media_ids)
    assert response.status_code == 422
    assert error(response)["code"] == "reference_images_invalid"


async def test_request_shapes_are_validated(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    with worker_report(VERIFIED):
        for body in (
            {"name": "X", "media_ids": [analysis_app.alice.media_id]},  # one image
            {"name": "   ", "media_ids": await _references(analysis_app)},
            {"name": "X", "media_ids": [], "extra": 1},
        ):
            assert (await _create(client, **body)).status_code == 422


async def test_a_profile_lifecycle(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    with worker_report(VERIFIED):
        created = await _create(client, name="Tiles", media_ids=await _references(analysis_app))
    profile_id = created.json()["profile"]["id"]
    fit_id = created.json()["job"]["id"]
    url = f"{PROFILES}/{profile_id}"
    headers = csrf_headers(client)

    renamed = await client.patch(url, json={"name": "Floor tiles"}, headers=headers)
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Floor tiles"
    early = await client.patch(url, json={"threshold": 0.2}, headers=headers)
    assert early.status_code == 409
    assert error(early)["code"] == "profile_not_ready"
    with worker_report(VERIFIED):
        busy = await client.post(f"{url}/refit", json={}, headers=headers)
    assert busy.status_code == 409
    assert error(busy)["code"] == "profile_busy"

    # A fit that ends without success leaves the profile failed; it can then be refitted.
    cancelled = await client.post(f"{ANALYSES}/{fit_id}/cancel", headers=headers)
    assert cancelled.status_code == 202
    assert (await client.get(url)).json()["status"] == "failed"
    third = await _image(client, 9)
    with worker_report(VERIFIED):
        refit = await client.post(
            f"{url}/refit",
            json={
                "media_ids": [analysis_app.alice.media_id, third]
                + [await _image(client, i) for i in range(5, 8)]
            },
            headers=headers,
        )
    assert refit.status_code == 202, refit.text
    assert refit.json()["profile"]["status"] == "building"
    assert refit.json()["job"]["id"] != fit_id
    assert third in refit.json()["profile"]["image_ids"]

    deleted = await client.delete(url, headers=headers)
    assert deleted.status_code == 204
    assert (await client.get(url)).status_code == 404
    assert sql("SELECT count(*) FROM analysis_jobs WHERE profile_id = :p", p=profile_id) == [(0,)]


async def test_a_ready_profile_takes_threshold_changes_and_analyses(
    analysis_app: AnalysisApp,
) -> None:
    client = analysis_app.alice.client
    headers = csrf_headers(client)
    with worker_report(VERIFIED):
        created = await _create(client, name="Parts", media_ids=await _references(analysis_app))
    profile_id = created.json()["profile"]["id"]
    # Not ready yet: analyses are refused.
    with worker_report(VERIFIED):
        early = await analyze(analysis_app.alice, profile_id)
    assert early.status_code == 409
    assert error(early)["code"] == "profile_not_ready"

    fit_id = uuid.UUID(created.json()["job"]["id"])
    assert analysis_app.runner().run(fit_id) == "succeeded"
    ready = (await client.get(f"{PROFILES}/{profile_id}")).json()
    assert ready["status"] == "ready" and 0 < ready["threshold"] <= 1
    changed = await client.patch(
        f"{PROFILES}/{profile_id}", json={"threshold": 0.225}, headers=headers
    )
    assert changed.status_code == 200
    assert changed.json()["threshold"] == 0.225
    for bad in (0, -1, 1.01, 1001):
        rejected = await client.patch(
            f"{PROFILES}/{profile_id}", json={"threshold": bad}, headers=headers
        )
        assert rejected.status_code == 422

    with worker_report(VERIFIED):
        analysis = await analyze(analysis_app.alice, profile_id)
    assert analysis.status_code == 202, analysis.text
    assert analysis.json()["profile_id"] == profile_id
    assert (await client.get("/api/v1/dashboard")).json()["profiles"] == {"ready": 1}
    detail = (await client.get(f"{PROFILES}/{profile_id}")).json()
    assert detail["analyses"] == 1
    # The profile's jobs: its analysis and its completed fit.
    listed = (await client.get(ANALYSES, params={"profile_id": profile_id})).json()["items"]
    assert [i["task"] for i in listed] == ["anomaly", "anomaly_fit"]
    only = await client.get(ANALYSES, params={"profile_id": profile_id, "task": "anomaly"})
    assert [i["id"] for i in only.json()["items"]] == [analysis.json()["id"]]
    # Bob cannot analyse with Alice's profile.
    with worker_report(VERIFIED):
        foreign = await analyze(analysis_app.bob, profile_id)
    assert foreign.status_code == 404
    assert analysis_app.runner().run(uuid.UUID(analysis.json()["id"])) == "succeeded"
    assert sql(
        "SELECT (params->>'threshold')::float FROM analysis_jobs WHERE id=:jid",
        jid=analysis.json()["id"],
    ) == [(0.225,)]


@pytest.mark.parametrize("method", ["local-contrast", "global-contrast"])
async def test_profile_history_export_and_held_out_metrics(
    analysis_app: AnalysisApp, method: str
) -> None:
    client = analysis_app.alice.client
    bob = analysis_app.bob.client
    headers = csrf_headers(client)
    refs = await _references(analysis_app)
    with worker_report({method: {"weights": "not_required"}}):
        created = await _create(client, name="Wheels", media_ids=refs, model_key=method)
    assert created.status_code == 202, created.text
    pid = created.json()["profile"]["id"]
    url = f"{PROFILES}/{pid}"

    def execute(jid: str) -> None:
        runner = analysis_app.runner()
        assert runner.run(uuid.UUID(jid)) == "succeeded"
        assert runner.run(uuid.UUID(jid)) == "not_claimed"

    execute(created.json()["job"]["id"])
    initial = (await client.get(url + "/history")).json()["versions"]
    assert len(initial) == 1
    v = initial[0]
    assert v["version"] == 1 and v["references"] == refs and len(v["scores"]) == 5
    assert v["statistics"]["mean"] == pytest.approx(sum(v["scores"]) / 5)
    assert v["calibration"]["method"] == method
    assert v["calibration"]["reference_quantile"] == 0.95
    assert v["threshold"] > v["p95"]

    async def inspect(mid: str, version: int) -> httpx.Response:
        with worker_report({method: {"weights": "not_required"}}):
            return await client.post(
                PROFILES + "/analyze",
                json=dict(profile_id=pid, media_id=mid, version=version),
                headers=headers,
            )

    first = await inspect(refs[0], 1)
    assert first.status_code == 202
    execute(first.json()["id"])
    changed = await client.patch(url, json={"threshold": 0.45}, headers=headers)
    assert changed.json()["version"] == 2
    assert (await inspect(refs[0], 1)).status_code == 409
    labels = []
    for seed, truth in [(7, False), (8, True)]:
        result = await inspect(await _image(client, seed), 2)
        assert result.status_code == 202
        jid = result.json()["id"]
        execute(jid)
        labels.append(dict(job_id=jid, anomalous=truth))
        exported = await client.get(f"{ANALYSES}/{jid}/export")
        assert exported.status_code == 200
        details = exported.json()
        assert details["analysis"]["params"]["profile_version"] == 2
        score = details["results"]["score"]
        assert details["results"]["anomalous"] == (score >= 0.45)
        assert (await client.get("/api/v1/jobs/" + jid + "/annotated")).headers[
            "content-type"
        ] == "image/png"
        assert (await bob.get(f"{ANALYSES}/{jid}/export")).status_code == 404

    async def evaluate(rows: list[dict[str, Any]], version: int = 2) -> httpx.Response:
        return await client.post(
            url + "/evaluate", json=dict(version=version, labels=rows), headers=headers
        )

    # The labels below exercise arithmetic only. They are not empirical quality evidence.
    measured = await evaluate(labels)
    assert measured.status_code == 200, measured.text
    metrics = measured.json()
    assert metrics["n"] == 2 and metrics["tp"] + metrics["fn"] == metrics["tn"] + metrics["fp"] == 1
    assert metrics["accuracy"] == (metrics["tp"] + metrics["tn"]) / 2
    assert (await evaluate(labels, 1)).status_code == 422
    assert (await evaluate([labels[0], labels[0]])).status_code == 422
    assert (await evaluate([labels[0], dict(labels[1], anomalous="true")])).status_code == 422
    reference = await inspect(refs[1], 2)
    execute(reference.json()["id"])
    assert (
        await evaluate([labels[0], dict(labels[1], job_id=reference.json()["id"])])
    ).status_code == 422
    for path in (url, url + "/history", url + "/export"):
        assert (await bob.get(path)).status_code == 404
        assert (await analysis_app.anonymous.get(path)).status_code == 401
    assert (
        await bob.post(
            url + "/evaluate", json=dict(version=2, labels=labels), headers=csrf_headers(bob)
        )
    ).status_code == 404
    assert (await bob.delete(url, headers=csrf_headers(bob))).status_code == 404
    assert (
        await bob.patch(url, json={"name": "Foreign"}, headers=csrf_headers(bob))
    ).status_code == 404
    assert (await client.patch(url, json={"name": "Rename"})).status_code == 403
    with worker_report({method: {"weights": "not_required"}}):
        refit = await client.post(
            url + "/refit",
            json={"media_ids": refs[1:] + [await _image(client, 10)]},
            headers=headers,
        )
    assert refit.status_code == 202
    execute(refit.json()["job"]["id"])
    export = await client.get(url + "/export")
    assert export.headers["content-disposition"].startswith("attachment;")
    assert "no-store" in export.headers["cache-control"]
    history = export.json()
    assert history["versions"][-1] == v
    assert [r["version"] for r in history["versions"]] == [3, 2, 1]
    assert [r["version"] for r in history["inspections"]] == [2, 2, 2, 1]
    assert history["versions"][1]["threshold"] == 0.45
    assert (await client.delete("/api/v1/media/" + refs[0], headers=headers)).status_code == 204
    assert (await client.get(url)).status_code == 404
    assert sql("SELECT count(*) FROM calibration_versions WHERE profile_id=:p", p=pid) == [(0,)]
