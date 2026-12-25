"""B9 settings and worker configuration: the owner's decisions (2026-11-29) pinned so they cannot
change silently: a 60 s deadline including cold model loading, a 15 s heartbeat, a 60 s
stale threshold, the prefork hard limit below the visibility timeout, two unfinished jobs per
workspace, the fake detector refused in production, and the task registered under the name the
API sends."""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.conftest import make_production_settings, make_settings
from visioniq.core.config import WorkerSettings
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY, enabled_models
from visioniq.modules.analysis.queue import SEND_ATTEMPTS, TASK_NAME
from visioniq.modules.analysis.reaper import STALE_AFTER_S
from visioniq.modules.analysis.runner import HEARTBEAT_INTERVAL_S
from visioniq.worker import app as worker_app
from visioniq.worker.maintenance import CLEANUP_INTERVAL_S, REAP_INTERVAL_S


def test_the_approved_values(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    assert settings.analysis_deadline_s == 60
    assert settings.max_active_jobs_per_workspace == 2
    assert settings.analysis_fake_detector_enabled is False
    assert settings.analysis_not_started_after_s == 2 * 60 * 60
    assert HEARTBEAT_INTERVAL_S == 15
    assert STALE_AFTER_S == 60 == 4 * HEARTBEAT_INTERVAL_S
    assert (REAP_INTERVAL_S, CLEANUP_INTERVAL_S) == (30, 3600)
    assert SEND_ATTEMPTS == 3


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("analysis_deadline_s", 0),
        ("analysis_deadline_s", 1801),
        ("max_active_jobs_per_workspace", 0),
        ("max_active_jobs_per_workspace", 21),
        ("analysis_not_started_after_s", 299),
    ],
)
def test_job_limits_cannot_be_switched_off(tmp_path: Path, field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, **{field: value})


def _api(path: Path) -> object:
    return make_production_settings(path, analysis_fake_detector_enabled=True)


def _worker(path: Path) -> object:
    from tests.conftest import build_settings

    return build_settings(
        WorkerSettings, path, environment="production", analysis_fake_detector_enabled=True
    )


def _notifier(path: Path) -> object:
    from tests.conftest import make_notifier_production_settings

    return make_notifier_production_settings(path, analysis_fake_detector_enabled=True)


@pytest.mark.parametrize("build", [_api, _worker, _notifier], ids=["api", "worker", "notifier"])
def test_production_refuses_the_fake_detector(
    tmp_path: Path, build: Callable[[Path], object]
) -> None:
    with pytest.raises(ValidationError, match="FAKE_DETECTOR_ENABLED must be false in production"):
        build(tmp_path)


def test_only_the_fake_detector_is_ever_enabled_for_jobs(tmp_path: Path) -> None:
    assert enabled_models(make_settings(tmp_path)) == {}
    assert list(enabled_models(make_settings(tmp_path, analysis_fake_detector_enabled=True))) == [
        FAKE_MODEL_KEY
    ]


def test_the_prefork_hard_limit_is_the_deadline_plus_grace_below_the_visibility_timeout(
    tmp_path: Path,
) -> None:
    app = worker_app.create_celery_app(make_settings(tmp_path))

    limit = app.conf.task_annotations[TASK_NAME]["time_limit"]
    assert limit == 60 + worker_app.HARD_TIME_LIMIT_GRACE_S == 90
    assert limit < app.conf.broker_transport_options["visibility_timeout"] == 2 * 60 * 60
    assert app.conf.task_acks_late is True
    assert app.conf.worker_prefetch_multiplier == 1
    assert (
        "soft_time_limit" not in app.conf.task_annotations[TASK_NAME]
    )  # state never depends on it


def test_the_hard_limit_must_stay_below_the_visibility_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_app, "VISIBILITY_TIMEOUT_S", 90)
    with pytest.raises(ValueError, match="below the timeout"):
        worker_app.create_celery_app(make_settings(tmp_path))


def test_the_worker_registers_the_task_the_api_sends() -> None:
    from visioniq.worker import live, tasks

    assert worker_app.TASK_MODULES == ["visioniq.worker.tasks", "visioniq.worker.live"]
    assert live.frame.name == "visioniq.frame"
    assert "visioniq.frame" in worker_app.celery_app.tasks
    assert worker_app.ANALYSIS_TASK_NAME == TASK_NAME
    assert tasks.run_analysis.name == TASK_NAME
    assert TASK_NAME in worker_app.celery_app.tasks


def test_a_malformed_message_is_ignored_without_logging_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from visioniq.worker import tasks

    assert tasks.run_analysis.run("../../etc/passwd") == "invalid_message"
    assert tasks.run_analysis.run(None) == "invalid_message"
    assert "passwd" not in caplog.text
