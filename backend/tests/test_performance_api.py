"""``/api/v1/performance`` (Performance Lab): every figure is computed from stored measurements.
Rows with known values are inserted, and the aggregates are checked against hand-computed ones."""

import csv
import io
import uuid
from typing import Any

import pytest

from tests import analysis_api_support as support
from tests.analysis_api_support import AnalysisApp, submit
from tests.auth_support import sql
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY

analysis_app = support.analysis_app
analysis_app_factory = support.analysis_app_factory
pytestmark = pytest.mark.integration

PERF = "/api/v1/performance"


def _insert(workspace: str, *, age: str = "0 minutes", **values: Any) -> None:
    row = {
        "source": "job",
        "task": "detection",
        "model_key": FAKE_MODEL_KEY,
        "device": "cpu",
        "frames": 1,
        "wall_ms": 100.0,
        "pre": 1.0,
        "inf": 8.0,
        "post": 1.0,
        "p95": None,
        "load": None,
        "cpu": None,
        "rss": None,
        "acc": None,
        **values,
    }
    sql(
        "INSERT INTO run_measurements (workspace_id, job_id, source, task, model_key, "
        "device, frames, wall_ms, preprocess_ms, inference_ms, postprocess_ms, p95_ms, load_ms, "
        "cpu_ms, peak_rss_mb, accelerator_mb, created_at) VALUES (:ws, NULL, :source, :task, "
        ":model_key, :device, :frames, :wall_ms, :pre, :inf, :post, :p95, :load, :cpu, :rss, "
        ":acc, now() - CAST(:age AS interval))",
        ws=workspace,
        age=age,
        **row,
    )


@pytest.fixture
def measured(analysis_app: AnalysisApp) -> AnalysisApp:
    ws = analysis_app.alice.workspace_id
    # Per-frame latencies 10, 20 and 30 ms.
    _insert(ws, wall_ms=100, pre=1, inf=8, post=1, load=500, cpu=20, rss=300)
    _insert(ws, wall_ms=50, pre=2, inf=16, post=2, cpu=30, rss=310)
    _insert(
        ws, source="live", frames=10, wall_ms=1000, pre=0, inf=30, post=0, cpu=100, rss=320, p95=35
    )
    _insert(ws, age="10 days", wall_ms=10, inf=1000)  # outside the default 7-day window
    _insert(analysis_app.bob.workspace_id, inf=5000)  # another workspace
    return analysis_app


async def test_the_summary_is_computed_from_the_rows(measured: AnalysisApp) -> None:
    response = await measured.alice.client.get(f"{PERF}/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["window"] == "7d"
    overall = body["overall"]
    assert overall["runs"] == 3
    assert overall["frames"] == 12
    assert overall["mean_latency_ms"] == pytest.approx(20.0)
    assert overall["median_latency_ms"] == pytest.approx(20.0)
    assert overall["p95_latency_ms"] == pytest.approx(29.0)  # linear interpolation over runs
    assert overall["mean_inference_ms"] == pytest.approx(18.0)
    assert overall["throughput_fps"] == pytest.approx(12 * 1000 / 1150)
    assert overall["mean_cpu_ms_per_frame"] == pytest.approx(150 / 12)
    assert overall["mean_load_ms"] == pytest.approx(500.0)
    assert overall["loads"] == 1
    assert overall["peak_rss_mb"] == pytest.approx(320.0)
    assert overall["peak_accelerator_mb"] is None
    groups = {g["source"]: g for g in body["groups"]}
    assert groups["job"]["runs"] == 2
    assert groups["job"]["mean_latency_ms"] == pytest.approx(15.0)
    assert groups["live"]["frames"] == 10
    assert groups["live"]["throughput_fps"] == pytest.approx(10.0)

    live = (await measured.alice.client.get(f"{PERF}/summary", params={"source": "live"})).json()
    assert live["overall"]["runs"] == 1
    month = (await measured.alice.client.get(f"{PERF}/summary", params={"window": "30d"})).json()
    assert month["overall"]["runs"] == 4
    other = (
        await measured.alice.client.get(f"{PERF}/summary", params={"model_key": "nope"})
    ).json()
    assert other["overall"]["runs"] == 0
    assert other["overall"]["mean_latency_ms"] is None


async def test_workspaces_see_only_their_own_measurements(measured: AnalysisApp) -> None:
    bob = (await measured.bob.client.get(f"{PERF}/summary")).json()
    assert bob["overall"]["runs"] == 1
    assert bob["overall"]["mean_inference_ms"] == pytest.approx(5000.0)


async def test_the_time_series(measured: AnalysisApp) -> None:
    body = (await measured.alice.client.get(f"{PERF}/timeseries", params={"window": "1h"})).json()
    assert body["bucket"] == "minute"
    assert sum(p["runs"] for p in body["points"]) == 3
    assert sum(p["frames"] for p in body["points"]) == 12
    month = (await measured.alice.client.get(f"{PERF}/timeseries", params={"window": "30d"})).json()
    assert month["bucket"] == "day"
    assert len(month["points"]) == 2  # today and ten days ago
    assert month["points"][0]["bucket"] < month["points"][1]["bucket"]


async def test_measurements_are_paged_newest_first(measured: AnalysisApp) -> None:
    client = measured.alice.client
    first = (await client.get(f"{PERF}/measurements", params={"limit": 2})).json()
    assert len(first["items"]) == 2
    assert first["items"][0]["id"] > first["items"][1]["id"]
    second = (
        await client.get(
            f"{PERF}/measurements", params={"limit": 2, "cursor": first["next_cursor"]}
        )
    ).json()
    assert len(second["items"]) == 1
    assert second["next_cursor"] is None
    assert first["items"][0]["source"] == "live"
    assert first["items"][0]["p95_ms"] == 35


async def test_the_csv_export(measured: AnalysisApp) -> None:
    response = await measured.alice.client.get(f"{PERF}/export", params={"window": "all"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert "visioniq-performance-all.csv" in response.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert len(rows) == 4
    assert {"model_key", "inference_ms", "wall_ms", "frames", "source"} <= set(rows[0])


@pytest.mark.parametrize(
    "params", [{"window": "2h"}, {"device": "gpu"}, {"source": "batch"}, {"limit": "0"}]
)
async def test_bad_filters_are_refused(measured: AnalysisApp, params: dict[str, str]) -> None:
    path = "measurements" if "limit" in params else "summary"
    assert (await measured.alice.client.get(f"{PERF}/{path}", params=params)).status_code == 422


async def test_a_real_job_records_one_measurement(analysis_app: AnalysisApp) -> None:
    created = (await submit(analysis_app.alice)).json()
    assert analysis_app.runner().run(uuid.UUID(created["id"])) == "succeeded"
    items = (await analysis_app.alice.client.get(f"{PERF}/measurements")).json()["items"]
    assert len(items) == 1
    item = items[0]
    assert item["job_id"] == created["id"]
    assert (item["source"], item["task"], item["frames"], item["device"]) == (
        "job",
        "detection",
        1,
        "cpu",
    )
    assert item["wall_ms"] >= item["inference_ms"] >= 0
    assert item["cpu_ms"] is not None
    assert item["peak_rss_mb"] > 0
