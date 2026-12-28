"""Celery application for ML workers.

Run with ``celery -A visioniq.worker.app:celery_app worker``.
Reliability settings are explained in docs/decisions/0005-background-jobs.md and pinned by
tests/test_worker_config.py so they cannot silently regress.
"""

from typing import Any

from celery import Celery
from celery.signals import setup_logging

from visioniq.core.config import Settings, get_worker_settings
from visioniq.core.logging import configure_logging

# Task modules are registered here as they are added (Phase 3+).
TASK_MODULES: list[str] = ["visioniq.worker.tasks", "visioniq.worker.live"]

ANALYSIS_TASK_NAME = "visioniq.analysis.run"  # visioniq.modules.analysis.queue.TASK_NAME
VISIBILITY_TIMEOUT_S = 2 * 60 * 60
# Prefork only (ADR-0013, decision 6c): Celery terminates a job's child process this long after
# the job's deadline. The `solo` pool of a native macOS worker has no time limits at all.
HARD_TIME_LIMIT_GRACE_S = 30


def create_celery_app(settings: Settings | None = None) -> Celery:
    settings = settings or get_worker_settings()
    hard_time_limit_s = settings.analysis_deadline_s + HARD_TIME_LIMIT_GRACE_S
    if hard_time_limit_s >= VISIBILITY_TIMEOUT_S:
        # A message redelivered while its job still runs would only be a no-op, but keep the
        # documented order: deadline < hard limit < visibility timeout.
        raise ValueError("the analysis deadline must leave the hard time limit below the timeout")
    app = Celery("visioniq", broker=settings.celery_broker_url, include=TASK_MODULES)
    app.conf.update(
        # PostgreSQL is the source of truth for job state; no Celery result backend.
        task_ignore_result=True,
        result_backend=None,
        # Ack only after the task finishes, and requeue if the worker process dies, so a crash
        # does not silently drop a job.
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        # One job per process at a time: long ML jobs must not wait in a prefetch buffer.
        worker_prefetch_multiplier=1,
        # Recycle processes periodically to bound memory growth from native ML libraries.
        worker_max_tasks_per_child=settings.worker_max_tasks_per_child,
        # JSON only: never unpickle broker messages.
        task_serializer="json",
        accept_content=["json"],
        task_default_queue="default",
        timezone="UTC",
        enable_utc=True,
        broker_connection_retry_on_startup=True,
        # With acks_late on Redis, an unacknowledged task is redelivered after this timeout.
        # It must exceed the longest task's time limit (enforced per task from Phase 4).
        broker_transport_options={"visibility_timeout": VISIBILITY_TIMEOUT_S},
        # The deadline (60 s by default) plus a grace period; enforced by prefork pools only.
        task_annotations={ANALYSIS_TASK_NAME: {"time_limit": hard_time_limit_s}},
        # We configure logging ourselves (structlog), see on_setup_logging below.
        worker_hijack_root_logger=False,
    )
    if settings.celery_quiet:
        app.conf.update(quiet_options())
    return app


# Quiet broker mode (VISIONIQ_CELERY_QUIET, scale-to-zero deployments; docs/cloud-deployment.md).
# Workers started in this mode also get QUIET_WORKER_ARGS (no heartbeat events, gossip or mingle);
# reliability settings above are unchanged.
QUIET_POLL_S = 20
QUIET_RESTORE_INTERVAL_S = 60
QUIET_WORKER_ARGS = ("--without-heartbeat", "--without-gossip", "--without-mingle")


def quiet_options() -> dict[str, Any]:
    return {
        # No remote control (pidbox) and no events: nothing is published while idle.
        "worker_enable_remote_control": False,
        "worker_send_task_events": False,
        "task_send_sent_event": False,
        "broker_transport_options": {
            "visibility_timeout": VISIBILITY_TIMEOUT_S,
            # An idle consumer re-issues BRPOP every 20 s instead of every second; a message
            # still wakes it at once (BRPOP returns as soon as one arrives).
            "polling_interval": QUIET_POLL_S,
            # Sweep for unacknowledged messages to restore every ~10 min instead of ~100 s; the
            # visibility timeout (2 h) is far longer, so recovery is not delayed meaningfully.
            "unacked_restore_interval": QUIET_RESTORE_INTERVAL_S,
        },
    }


@setup_logging.connect
def on_setup_logging(**_: Any) -> None:
    """Connecting to this signal stops Celery from installing its own log handlers."""
    configure_logging(get_worker_settings())


celery_app = create_celery_app()
