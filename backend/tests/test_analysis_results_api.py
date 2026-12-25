"""Analysis results over HTTP: annotated images, exports, retries, list filters, and which
submissions each task accepts (model availability comes from worker reports in Redis DB 15).

Jobs run through the real :class:`~visioniq.modules.analysis.runner.JobRunner` with the fake
detector, so the stored results are exactly the fake's three boxes."""

import csv
import io
import json
import uuid
from typing import Any

import httpx
import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from tests import analysis_api_support as support
from tests.analysis_api_support import ANALYSES, AnalysisApp, error, submit, worker_report
from tests.analysis_support import Script
from tests.auth_support import csrf_headers, sql
from tests.conftest import TEST_DATABASE_URL
from visioniq.modules.analysis.service import _csv_cell
from visioniq.worker.dispatch import dispatch

analysis_app = support.analysis_app
analysis_app_factory = support.analysis_app_factory
pytestmark = pytest.mark.integration

CLASSIFIER = "resnet50"
SEGMENTER = "rgb-kmeans-4"


async def _succeeded(app: AnalysisApp, confidence: float = 0.2) -> str:
    created = await submit(app.alice, params={"confidence": confidence})
    assert created.status_code == 202, created.text
    job_id: str = created.json()["id"]
    assert app.runner().run(uuid.UUID(job_id)) == "succeeded"
    return job_id


def _image(response: httpx.Response) -> Image.Image:
    image = Image.open(io.BytesIO(response.content))
    image.load()
    return image


# ── annotated images ──────────────────────────────────────────


async def test_annotated_images_draw_the_boxes(analysis_app: AnalysisApp) -> None:
    job_id = await _succeeded(analysis_app)
    client = analysis_app.alice.client
    original = await client.get(f"/api/v1/media/{analysis_app.alice.media_id}/content")
    assert original.status_code == 200
    plain = _image(original).convert("RGB")

    drawn = await client.get(f"{ANALYSES}/{job_id}/annotated")
    assert drawn.status_code == 200
    assert drawn.headers["content-type"] == "image/png"
    assert drawn.headers["cache-control"] == "private, no-store"
    assert drawn.headers["content-disposition"].startswith("inline;")
    annotated = _image(drawn).convert("RGB")
    assert annotated.size == plain.size == (120, 80)
    assert annotated.tobytes() != plain.tobytes()

    # Hiding every detected class (person 1, car 3, dog 18) leaves the input unchanged.
    hidden = await client.get(f"{ANALYSES}/{job_id}/annotated", params={"hide": "1,3,18"})
    assert _image(hidden).convert("RGB").tobytes() == plain.tobytes()
    # So does a confidence filter above every score (the best box scores 0.92).
    filtered = await client.get(f"{ANALYSES}/{job_id}/annotated", params={"min_confidence": 0.95})
    assert _image(filtered).convert("RGB").tobytes() == plain.tobytes()

    jpeg = await client.get(
        f"{ANALYSES}/{job_id}/annotated", params={"format": "jpeg", "download": "true"}
    )
    assert jpeg.headers["content-type"] == "image/jpeg"
    assert jpeg.headers["content-disposition"].startswith("attachment;")
    assert _image(jpeg).format == "JPEG"

    for bad in ({"hide": "person"}, {"opacity": "2"}, {"format": "gif"}):
        assert (await client.get(f"{ANALYSES}/{job_id}/annotated", params=bad)).status_code == 422


# ── exports ───────────────────────────────────────────────────


async def test_exports_hold_every_stored_result(analysis_app: AnalysisApp) -> None:
    job_id = await _succeeded(analysis_app)
    client = analysis_app.alice.client

    exported = await client.get(f"{ANALYSES}/{job_id}/export")
    assert exported.status_code == 200
    assert exported.headers["content-type"] == "application/json"
    assert exported.headers["content-disposition"].startswith("attachment;")
    document = json.loads(exported.content)
    assert document["format"] == "visioniq-analysis-export"
    assert document["analysis"]["id"] == job_id
    assert document["analysis"]["status"] == "succeeded"
    rows = document["results"]["detections"]
    assert [r["class_name"] for r in rows] == ["person", "car", "dog"]
    assert rows[0]["confidence"] == pytest.approx(0.92)

    table = await client.get(f"{ANALYSES}/{job_id}/export", params={"format": "csv"})
    assert table.headers["content-type"] == "text/csv; charset=utf-8"
    parsed = list(csv.DictReader(io.StringIO(table.text)))
    assert [r["class_name"] for r in parsed] == ["person", "car", "dog"]
    assert {"x1", "y1", "x2", "y2", "confidence"} <= set(parsed[0])
    # A table of another task does not exist for a detection.
    wrong = await client.get(
        f"{ANALYSES}/{job_id}/export", params={"format": "csv", "table": "frames"}
    )
    assert wrong.status_code == 404


def test_csv_cells_cannot_start_a_formula() -> None:
    assert _csv_cell("=HYPERLINK(1)") == "'=HYPERLINK(1)"
    for text in ("+1", "-1", "@SUM(A1)", "\tx", "\rx"):
        assert _csv_cell(text) == "'" + text
    assert _csv_cell("person") == "person"
    assert _csv_cell(0.1234567891) == 0.123457
    assert _csv_cell(3) == 3


async def test_results_are_not_ready_before_success(analysis_app: AnalysisApp) -> None:
    created = (await submit(analysis_app.alice)).json()
    client = analysis_app.alice.client
    export = await client.get(f"{ANALYSES}/{created['id']}/export")
    assert export.status_code == 409
    assert error(export)["code"] == "result_not_ready"
    rendered = await client.get(f"{ANALYSES}/{created['id']}/annotated")
    assert rendered.status_code == 409
    # Results of another task are simply not there.
    assert (await client.get(f"{ANALYSES}/{created['id']}/classification")).status_code == 404
    assert (await client.get(f"{ANALYSES}/{created['id']}/artifacts")).json() == {"items": []}
    assert (await client.get(f"{ANALYSES}/{created['id']}/artifacts/mask")).status_code == 404


async def test_another_workspace_cannot_read_results(analysis_app: AnalysisApp) -> None:
    job_id = await _succeeded(analysis_app)
    bob = analysis_app.bob.client
    for path in ("annotated", "export", "artifacts", "detections"):
        assert (await bob.get(f"{ANALYSES}/{job_id}/{path}")).status_code == 404


# ── retry ─────────────────────────────────────────────────────


async def test_a_finished_analysis_can_be_retried(analysis_app: AnalysisApp) -> None:
    created = (await submit(analysis_app.alice, params={"confidence": 0.3})).json()
    failing = Script(error=RuntimeError("model exploded"))
    assert analysis_app.runner(failing).run(uuid.UUID(created["id"])) == "failed:inference_failed"
    client = analysis_app.alice.client
    failed = (await client.get(f"{ANALYSES}/{created['id']}")).json()
    assert failed["status"] == "failed"
    assert failed["error_code"] == "inference_failed"

    retried = await client.post(f"{ANALYSES}/{created['id']}/retry", headers=csrf_headers(client))
    assert retried.status_code == 202, retried.text
    again = retried.json()
    assert again["status"] == "queued"
    assert again["retry_of_id"] == created["id"]
    assert again["params"] == failed["params"]
    assert retried.headers["location"] == f"{ANALYSES}/{again['id']}"
    assert analysis_app.queue.sent[-1] == uuid.UUID(again["id"])

    # Only finished analyses can be retried; another workspace's is not found.
    busy = await client.post(f"{ANALYSES}/{again['id']}/retry", headers=csrf_headers(client))
    assert busy.status_code == 409
    bob = analysis_app.bob.client
    foreign = await bob.post(f"{ANALYSES}/{created['id']}/retry", headers=csrf_headers(bob))
    assert foreign.status_code == 404
    assert analysis_app.runner().run(uuid.UUID(again["id"])) == "succeeded"


# ── list filters ──────────────────────────────────────────────


async def test_the_list_filters_by_status_task_and_name(analysis_app: AnalysisApp) -> None:
    ok = await _succeeded(analysis_app)
    failing = (await submit(analysis_app.alice)).json()
    analysis_app.runner(Script(error=RuntimeError("x"))).run(uuid.UUID(failing["id"]))
    client = analysis_app.alice.client

    async def ids(**params: Any) -> list[str]:
        response = await client.get(ANALYSES, params=params)
        assert response.status_code == 200
        return [item["id"] for item in response.json()["items"]]

    assert await ids() == [failing["id"], ok]
    assert await ids(status="failed") == [failing["id"]]
    assert await ids(status="succeeded") == [ok]
    assert await ids(task="classification") == []
    assert await ids(task="detection", model_key="detect-fake-v1") == [failing["id"], ok]
    name = (await client.get(f"/api/v1/media/{analysis_app.alice.media_id}")).json()["display_name"]
    assert await ids(q=name[: max(1, len(name) // 2)].upper()) == [failing["id"], ok]
    assert await ids(q="no-such-file-name") == []
    assert await ids(media_id=analysis_app.alice.media_id) == [failing["id"], ok]
    assert await ids(media_id=analysis_app.bob.media_id) == []
    assert (await client.get(ANALYSES, params={"status": "bogus"})).status_code == 422
    items = (await client.get(ANALYSES)).json()["items"]
    assert items[0]["media_name"] == name


async def enqueue(
    app: AnalysisApp, task: str, model_key: str, params: dict[str, Any] | None = None
) -> httpx.Response:
    member = app.alice
    return await member.client.post(
        f"/api/v1/media/images/{member.media_id}/analyze",
        json=dict(task=task, model_name=model_key, **(params or {})),
        headers=csrf_headers(member.client),
    )


async def test_a_model_of_another_task_is_refused(analysis_app: AnalysisApp) -> None:
    for task, key in [
        ("classification", "fasterrcnn-resnet50-fpn-v2"),
        ("segmentation", CLASSIFIER),
    ]:
        with worker_report({key: {"weights": "verified"}}):
            r = await enqueue(analysis_app, task, key)
        assert r.status_code == 400
        assert error(r)["message"] == "Incompatible model"
    assert not sql("SELECT id FROM analysis_jobs")
    assert analysis_app.queue.sent == []


@pytest.mark.parametrize(
    "report",
    [
        None,  # no worker at all
        {"weights": "missing"},
        {"weights": "checksum_mismatch"},
        {"weights": "verified", "loaded": False, "error": "load_failed"},
    ],
)
async def test_a_real_model_needs_a_worker_that_can_serve_it(
    analysis_app: AnalysisApp, report: dict[str, Any] | None
) -> None:
    models = {CLASSIFIER: report} if report is not None else {}
    with worker_report(models):
        response = await enqueue(analysis_app, task="classification", model_key=CLASSIFIER)
    assert response.status_code == 503
    assert error(response)["code"] == "model_offline"
    assert not sql("SELECT id FROM analysis_jobs")
    assert analysis_app.queue.sent == []


async def test_a_live_worker_does_not_serve_analyses(analysis_app: AnalysisApp) -> None:
    with worker_report({CLASSIFIER: {"weights": "verified"}}, role="live"):
        response = await enqueue(analysis_app, task="classification", model_key=CLASSIFIER)
    assert response.status_code == 503


@pytest.mark.parametrize(
    ("task", "model", "params"),
    [
        ("classification", CLASSIFIER, {"top_k": 3}),
        ("segmentation", SEGMENTER, {}),
    ],
)
async def test_real_models_are_accepted_while_a_worker_reports_them(
    analysis_app: AnalysisApp, task: str, model: str, params: dict[str, Any]
) -> None:
    with worker_report({model: {"weights": "verified", "loaded": True, "load_ms": 900.0}}):
        response = await enqueue(analysis_app, task=task, model_key=model, params=params)
    assert response.status_code == 202, response.text
    job = response.json()
    assert (job["task"], job["model_name"], job["state"]) == (task, model, "queued")
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    assert dispatch(sessionmaker(engine), analysis_app.queue) == 1
    assert analysis_app.queue.sent == [uuid.UUID(job["id"])]
    assert analysis_app.queue.long_sent == []  # image tasks use the short queue


async def test_input_kinds_and_profiles_are_checked(analysis_app: AnalysisApp) -> None:
    from visioniq.ml.catalogue import DET

    client = analysis_app.alice.client
    with worker_report({DET: {"weights": "verified"}}):
        video = await enqueue(analysis_app, "video", DET)
    assert video.status_code == 400 and error(video)["message"] == "Incompatible input"
    url = "/api/v1/anomaly-profiles/analyze"
    body = {"media_id": analysis_app.alice.media_id}
    missing = await client.post(url, json=body, headers=csrf_headers(client))
    assert missing.status_code == 422
    body["profile_id"] = str(uuid.uuid4())
    body["model_key"] = "local-contrast"
    offline = await client.post(url, json=body, headers=csrf_headers(client))
    assert offline.status_code == 503 and error(offline)["code"] == "model_offline"
    with worker_report({"local-contrast": {"weights": "not_required"}}):
        unknown = await client.post(url, json=body, headers=csrf_headers(client))
    assert unknown.status_code == 404
    assert not sql("SELECT id FROM analysis_jobs")
    assert not analysis_app.queue.sent
