"""Persisted calibration, result and benchmark contracts for the recovery API."""

from statistics import mean, median
from uuid import UUID, uuid4

import pytest
from PIL import Image

from tests import media_support, test_analysis_api
from tests.auth_support import csrf_headers, sql
from visioniq.ml.catalogue import CLS, DET

analysis_app = test_analysis_api.analysis_app
analysis_app_factory = test_analysis_api.analysis_app_factory
pytestmark = pytest.mark.integration
API = "/api/v1"


async def submit(member, task="anomaly", method="local-contrast", media=None, **options):
    return await member.client.post(
        f"{API}/media/images/{media or member.media_id}/analyze",
        headers=csrf_headers(member.client),
        json=dict(task=task, model_name=method, **options),
    )


async def test_normal_reference_calibration_checks_content_method_and_scope(analysis_app):
    member = analysis_app.alice
    runner = analysis_app.runner()
    jobs = []
    for i in range(5):
        im = Image.new("RGB", (48, 32), (20 * i, 25, 30))
        response = await member.client.post(
            API + "/media",
            content=media_support.png(image=im),
            headers={**csrf_headers(member.client), "Content-Type": "image/png"},
        )
        assert response.status_code == 201
        created = await submit(member, media=response.json()["id"])
        assert created.status_code == 202
        jid = created.json()["id"]
        assert runner.run(UUID(jid)) == "succeeded"
        jobs.append(jid)

    async def calibrate(client, ids, method="local-contrast"):
        return await client.post(
            API + "/calibration?method=" + method, json=ids, headers=csrf_headers(client)
        )

    result = await calibrate(member.client, jobs)
    assert result.status_code == 200 and result.json() == dict(count=5, p95=0.0, threshold=0.01)
    assert (await calibrate(analysis_app.bob.client, jobs)).status_code == 422
    for ids in [jobs[:4], jobs + [jobs[0]], jobs[:-1] + [str(uuid4())]]:
        assert (await calibrate(member.client, ids)).status_code == 422
    assert (await calibrate(member.client, jobs, "global-contrast")).status_code == 422
    assert (await calibrate(member.client, jobs, CLS)).status_code == 422
    same_source = (await member.client.get(API + "/jobs/" + jobs[0])).json()["media_id"]
    repeated = (await submit(member, media=same_source)).json()["id"]
    assert runner.run(UUID(repeated)) == "succeeded"
    assert (await calibrate(member.client, jobs + [repeated])).status_code == 422


async def test_real_measurement_values_are_scoped_and_deleted_with_input(analysis_app):
    a = analysis_app.alice
    b = analysis_app.bob
    response = await submit(a, "benchmark", "global-contrast", iterations=20, warmup=2)
    assert response.status_code == 202
    jid = response.json()["id"]
    path = API + "/jobs/" + jid
    assert analysis_app.runner().run(UUID(jid)) == "succeeded"
    summary = (await a.client.get(path)).json()
    assert summary["end_to_end_ms"] >= summary["duration_ms"] > 0
    (run,) = summary["result"]["runs"]
    rows = sql("SELECT iteration,samples FROM performance_measurements ORDER BY iteration")
    assert [r[0] for r in rows] == list(range(20))
    assert [r[1] for r in rows] == run["samples"]
    samples = sorted(row[1]["inference_ms"] for row in rows)
    assert run["mean_ms"] == pytest.approx(mean(samples))
    assert run["median_ms"] == pytest.approx(median(samples))
    assert run["p95_ms"] == pytest.approx(samples[18] * 0.95 + samples[19] * 0.05)
    assert run["fps"] == pytest.approx(1000 / mean(r[1]["total_ms"] for r in rows))
    assert (await b.client.get(path)).status_code == 404
    assert (await b.client.get(API + "/jobs?q=benchmark")).json() == []
    assert (await b.client.get(API + "/dashboard")).json()["mean_ms"] is None
    assert (
        await a.client.delete(API + "/media/images/" + a.media_id, headers=csrf_headers(a.client))
    ).status_code == 204
    assert not sql("SELECT job_id FROM performance_measurements")
    assert (await a.client.get(path)).status_code == 404


async def test_pending_cancel_retry_and_result_filtering(analysis_app):
    member = analysis_app.alice
    client = member.client
    r = await submit(member, "segmentation", "rgb-kmeans-4")
    assert r.status_code == 202
    jid = r.json()["id"]
    path = API + "/jobs/" + jid
    assert (await client.get(path + "/annotated")).status_code == 404
    assert (await client.post(path + "/retry", headers=csrf_headers(client))).status_code == 409
    assert (await client.post(path + "/cancel", headers=csrf_headers(client))).status_code == 200
    runner = analysis_app.runner()
    assert runner.run(UUID(jid)) == "not_claimed"
    retry = await client.post(path + "/retry", headers=csrf_headers(client))
    assert retry.status_code == 202
    second = retry.json()["id"]
    assert second != jid
    assert runner.run(UUID(second)) == "succeeded"
    details = (await client.get(API + "/jobs/" + second)).json()
    assert details["options"] == r.json()["options"]
    assert details["result"]["regions"]
    assert details["annotated_available"]
    assert (await client.get(API + "/jobs/" + second + "/annotated")).content.startswith(b"\x89PNG")
    for query, expected in [
        ("status=cancelled", [jid]),
        ("status=completed", [second]),
        ("q=rgb-kmeans", [second, jid]),
        ("q=segmentation&offset=1", [jid]),
        ("limit_rows=1", [second]),
        ("q=%25", []),
        ("q=" + jid, [jid]),
    ]:
        assert [x["id"] for x in (await client.get(API + "/jobs?" + query)).json()] == expected
    dashboard = (await client.get(API + "/dashboard")).json()
    assert dashboard["jobs_total"] == 2 and dashboard["completed"] == dashboard["cancelled"] == 1
    assert dashboard["distribution"] == {"segmentation": 2}
    assert [j["id"] for j in dashboard["recent_jobs"]] == [second, jid]


async def test_wrong_tasks_scores_and_comparison_models(analysis_app):
    member = analysis_app.alice
    for method, task in [(CLS, "segmentation"), (DET, "classification"), ("unknown", "detection")]:
        assert (await submit(member, task, method)).status_code == 400
    for options in [
        dict(threshold=-0.01),
        dict(threshold=1.5),
        dict(top_k=21),
        dict(warmup=0),
        dict(iterations=0),
        dict(workspace_id=str(uuid4())),
    ]:
        assert (await submit(member, **options)).status_code == 422
    for compare in [None, "global-contrast", CLS, "unknown"]:
        assert (
            await submit(member, "comparison", "global-contrast", compare=compare)
        ).status_code == 400
    assert not sql("SELECT id FROM analysis_jobs")
