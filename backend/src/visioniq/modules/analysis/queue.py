"""Sending a job to the workers (ADR-0013, decision 3; ADR-0005).

The API sends the task **by name** through a producer-only Celery app: it never imports the
worker's task code. The message carries **only the job ID**; the worker re-reads everything else
from PostgreSQL and trusts nothing in the message.

Sending is the only retried step of a submission (owner decision B): at most
:data:`SEND_ATTEMPTS` attempts, about 1.5 s in all, with short socket timeouts. If it still
fails, the caller marks the job ``failed`` (``queue_unavailable``) and answers 503. Sending is
blocking; the API calls it in a worker thread with an overall timeout.
"""

import uuid
from typing import Any, Final, Protocol

from celery import Celery

from visioniq.core.config import Settings

TASK_NAME: Final = "visioniq.analysis.run"
SEND_ATTEMPTS: Final = 3
SEND_TIMEOUT_S: Final = 5.0  # the API gives up waiting after this, whatever Celery is doing
_RETRY_POLICY: Final = {
    "max_retries": SEND_ATTEMPTS - 1,
    "interval_start": 0,
    "interval_step": 0.5,
    "interval_max": 1.0,
}


class QueueUnavailableError(Exception):
    """The message could not be sent. Never carries broker details."""


class JobQueue(Protocol):
    def send(self, job_id: uuid.UUID) -> None: ...
    def send_long(self, job_id: uuid.UUID) -> None: ...

    def close(self) -> None: ...


def message_args(job_id: uuid.UUID) -> list[str]:
    """The whole payload of a job message."""
    return [str(job_id)]


class CeleryJobQueue:
    def __init__(self, settings: Settings) -> None:
        app = Celery("visioniq-api", broker=settings.celery_broker_url)
        app.conf.update(
            task_serializer="json",
            accept_content=["json"],
            task_default_queue="default",
            broker_connection_retry_on_startup=False,
            broker_connection_timeout=2,
            broker_transport_options={
                "visibility_timeout": 2 * 60 * 60,  # the worker's value (ADR-0005)
                "socket_timeout": 2,
                "socket_connect_timeout": 2,
            },
        )
        self._app = app

    def send(self, job_id: uuid.UUID) -> None:
        self._publish(job_id, self._app.conf.task_default_queue)

    def send_long(self, job_id: uuid.UUID) -> None:
        self._publish(job_id, "long")

    def _publish(self, job_id: uuid.UUID, queue: str) -> None:
        try:
            self._app.send_task(
                TASK_NAME,
                args=message_args(job_id),
                queue=queue,
                retry=True,
                retry_policy=_RETRY_POLICY,
            )
        except Exception as exc:  # any broker or transport failure
            raise QueueUnavailableError(type(exc).__name__) from None

    def close(self) -> None:
        self._app.close()

    @property
    def app(self) -> Any:
        return self._app
