"""Celery tasks: thin wrappers around services (architecture rule; ADR-0013, decision 5).

The message carries only the job ID; everything else is read from PostgreSQL by
:class:`~visioniq.modules.analysis.runner.JobRunner`. Each worker process builds its runner (a
database engine, the media storage and its :class:`~visioniq.ml.manager.ModelManager`) lazily, on
its first job. Workspace jobs use the inference kernels in ml.analysis. The historical fake detector
is an opt-in fixture for legacy API tests.
"""

import uuid
from functools import cache

from sqlalchemy.orm import sessionmaker

from visioniq.core.config import get_worker_settings
from visioniq.core.logging import get_logger
from visioniq.db.session import create_sync_engine
from visioniq.ml.manager import ModelManager
from visioniq.modules.analysis.detectors import create_detector, enabled_models
from visioniq.modules.analysis.queue import TASK_NAME
from visioniq.modules.analysis.runner import JobRunner
from visioniq.storage.local import LocalStorage
from visioniq.worker.app import celery_app
from visioniq.worker.wake import touch_activity

logger = get_logger(__name__)


@cache
def get_runner() -> JobRunner:
    settings = get_worker_settings()
    engine = create_sync_engine(settings, application_name="visioniq-worker")
    return JobRunner(
        sessionmaker(engine, expire_on_commit=False, autoflush=False),
        LocalStorage(settings.media_root, min_free_bytes=settings.media_min_free_bytes),
        ModelManager(enabled_models(settings), create_detector, max_loaded=1),
        deadline_s=settings.analysis_deadline_s,
        max_image_bytes=settings.max_image_bytes,
        max_image_pixels=settings.max_image_pixels,
    )


@celery_app.task(name=TASK_NAME, ignore_result=True)
def run_analysis(job_id: str) -> str:
    try:
        parsed = uuid.UUID(job_id)
    except (TypeError, ValueError, AttributeError):
        logger.warning("job_message_invalid")  # never logs the payload
        return "invalid_message"
    touch_activity()
    try:
        return get_runner().run(parsed)
    finally:
        touch_activity()
