"""``/api/v1/models`` and ``/api/v1/system/workers`` (Model Lab): the catalogue, availability
derived only from live worker reports (Redis DB 15), usage measured by this workspace, and
worker health. A model is never shown as available unless a worker says it can serve it."""

import re
import uuid
from typing import Any

import pytest

from tests import analysis_api_support as support
from tests.analysis_api_support import AnalysisApp, submit, worker_report
from visioniq.ml.catalogue import DET as DETECTOR
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY
from visioniq.modules.model_catalog.specs import REGISTRY

analysis_app = support.analysis_app
analysis_app_factory = support.analysis_app_factory


pytestmark = pytest.mark.integration


async def _models(app: AnalysisApp, **params: str) -> dict[str, Any]:
    response = await app.alice.client.get("/api/v1/catalog", params=params)
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


async def test_the_catalogue_lists_every_model_with_its_card(analysis_app: AnalysisApp) -> None:
    body = await _models(analysis_app)
    items = {item["key"]: item for item in body["items"]}
    assert set(items) == {*REGISTRY, FAKE_MODEL_KEY}
    assert body["status_available"] is True
    for key, spec in REGISTRY.items():
        item = items[key]
        assert item["task"] == spec.task
        assert item["development_only"] is False
        assert item["weights_sha256"] == spec.digest
        assert item["card"]["weights_license"]
        assert item["class_count"] == len(spec.class_names)
        # Nobody reports anything: nothing real is available, for analyses or live.
        assert item["jobs"] == {
            "available": False,
            "reason": "no_worker",
            "loaded_on": 0,
            "workers": 0,
            "device": None,
            "load_ms": None,
            "error": None,
        }
        assert item["live"]["available"] is False
    fake = items[FAKE_MODEL_KEY]
    assert fake["development_only"] is True
    assert fake["jobs"]["available"] is True
    assert fake["live"]["available"] is False  # live needs a live worker that reports it

    detection = await _models(analysis_app, task="detection")
    assert {i["task"] for i in detection["items"]} == {"detection"}


@pytest.mark.parametrize(
    ("report", "available", "reason"),
    [
        ({"weights": "missing"}, False, "weights_missing"),
        ({"weights": "checksum_mismatch"}, False, "checksum_mismatch"),
        ({"weights": "verified", "error": "load_failed"}, False, "load_failed"),
        ({"weights": "verified"}, True, "available"),
        ({"weights": "verified", "loaded": True, "load_ms": 812.5}, True, "available"),
    ],
)
async def test_availability_follows_the_worker_report(
    analysis_app: AnalysisApp, report: dict[str, Any], available: bool, reason: str
) -> None:
    with worker_report({DETECTOR: report}):
        body = await _models(analysis_app)
    item = next(i for i in body["items"] if i["key"] == DETECTOR)
    assert item["jobs"]["available"] is available
    assert item["jobs"]["reason"] == reason
    assert item["jobs"]["workers"] == 1
    assert item["jobs"]["loaded_on"] == (1 if report.get("loaded") else 0)
    if reason == "load_failed":
        assert item["jobs"]["error"] == "load_failed"
    if available:
        assert item["jobs"]["device"] == "cpu"
        assert item["jobs"]["load_ms"] == report.get("load_ms")
    assert item["live"]["available"] is False
    assert body["workers_seen"] == 1


async def test_one_good_worker_is_enough(analysis_app: AnalysisApp) -> None:
    with (
        worker_report({DETECTOR: {"weights": "missing"}}),
        worker_report({DETECTOR: {"weights": "verified", "loaded": True}}),
    ):
        item = next(i for i in (await _models(analysis_app))["items"] if i["key"] == DETECTOR)
    assert (item["jobs"]["available"], item["jobs"]["workers"], item["jobs"]["loaded_on"]) == (
        True,
        2,
        1,
    )


async def test_a_model_page_has_its_classes_and_measured_usage(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    empty = (await client.get(f"/api/v1/models/{FAKE_MODEL_KEY}")).json()
    assert empty["usage"] == {
        "runs": 0,
        "frames": 0,
        "mean_latency_ms": None,
        "p95_latency_ms": None,
        "mean_load_ms": None,
        "last_run_at": None,
    }
    assert empty["class_names"][1] == "person"
    assert len(empty["class_names"]) == empty["class_count"]

    created = (await submit(analysis_app.alice)).json()
    assert analysis_app.runner().run(uuid.UUID(created["id"])) == "succeeded"
    used = (await client.get(f"/api/v1/models/{FAKE_MODEL_KEY}")).json()["usage"]
    assert used["runs"] == 1
    assert used["frames"] == 1
    assert used["mean_latency_ms"] is not None
    assert used["mean_load_ms"] is not None  # the run loaded the model
    assert used["last_run_at"] is not None
    # Bob's workspace measured nothing.
    bob = (await analysis_app.bob.client.get(f"/api/v1/models/{FAKE_MODEL_KEY}")).json()
    assert bob["usage"]["runs"] == 0
    assert (await client.get("/api/v1/models/no-such-model")).status_code == 404


async def test_worker_health_shows_workers_without_naming_hosts(
    analysis_app: AnalysisApp,
) -> None:
    client = analysis_app.alice.client
    await submit(analysis_app.alice)
    with (
        worker_report({DETECTOR: {"weights": "verified", "loaded": True}}) as jobs_worker,
        worker_report({DETECTOR: {"weights": "verified"}}, role="live") as live_worker,
    ):
        response = await client.get("/api/v1/system/workers")
    assert response.status_code == 200
    body = response.json()
    assert body["status_available"] is True
    assert sorted(w["role"] for w in body["workers"]) == ["jobs", "live"]
    for worker in body["workers"]:
        assert re.fullmatch(r"worker-[0-9a-f]{10}", worker["worker_id"])
        assert worker["framework"] == {"torch": "test"}
        assert worker["uptime_s"] >= 59
        assert worker["models"][0]["key"] == DETECTOR
    assert jobs_worker not in response.text
    assert live_worker not in response.text
    assert body["queue"] == {"queued": 1, "running": 0, "cancelling": 0}
    # Bob's queue is his own.
    bob = (await analysis_app.bob.client.get("/api/v1/system/workers")).json()
    assert bob["queue"] == {"queued": 0, "running": 0, "cancelling": 0}


async def test_the_catalogue_needs_a_session(analysis_app: AnalysisApp) -> None:
    for path in ("/api/v1/catalog", f"/api/v1/models/{DETECTOR}", "/api/v1/system/workers"):
        assert (await analysis_app.anonymous.get(path)).status_code == 401
