"""The job status machine (ADR-0013, decision 8). Every change is a compare-and-set (decision 4):
a write names the statuses it expects, and a write that matches no row changes nothing.

- ``queued`` → ``running``, ``cancelled``, or ``failed`` (``queue_unavailable``, ``not_started``)
- ``running`` → ``succeeded``, ``cancelling``, or ``failed`` (``media_unavailable``,
  ``decode_failed``, ``model_unavailable``, ``inference_failed``, ``timeout``, ``worker_lost``)
- ``cancelling`` → ``cancelled`` (never ``succeeded``: the final write requires ``running``)
"""

from enum import StrEnum
from typing import Final


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    CANCELLING = "cancelling"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobError(StrEnum):
    """Why a job failed: stored with every ``failed`` job, and nothing else is."""

    QUEUE_UNAVAILABLE = "queue_unavailable"
    NOT_STARTED = "not_started"
    MEDIA_UNAVAILABLE = "media_unavailable"
    DECODE_FAILED = "decode_failed"
    MODEL_UNAVAILABLE = "model_unavailable"
    INFERENCE_FAILED = "inference_failed"
    TIMEOUT = "timeout"
    WORKER_LOST = "worker_lost"


class Task(StrEnum):
    DETECTION = "detection"
    CLASSIFICATION = "classification"
    SEGMENTATION = "segmentation"
    ANOMALY = "anomaly"
    ANOMALY_FIT = "anomaly_fit"
    VIDEO = "video"
    TRACKING = "tracking"
    COMPARISON = "comparison"
    BENCHMARK = "benchmark"


UNFINISHED: Final = frozenset({JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.CANCELLING})
FINISHED: Final = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED})

TRANSITIONS: Final[dict[JobStatus, frozenset[JobStatus]]] = {
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.CANCELLED, JobStatus.FAILED}),
    JobStatus.RUNNING: frozenset({JobStatus.SUCCEEDED, JobStatus.CANCELLING, JobStatus.FAILED}),
    JobStatus.CANCELLING: frozenset({JobStatus.CANCELLED}),
    JobStatus.SUCCEEDED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
}

# Which failure reasons each status may record (``failed`` from ``queued`` or ``running``).
QUEUED_FAILURES: Final = frozenset({JobError.QUEUE_UNAVAILABLE, JobError.NOT_STARTED})
RUNNING_FAILURES: Final = frozenset(set(JobError) - QUEUED_FAILURES)


def allowed(source: JobStatus, target: JobStatus) -> bool:
    return target in TRANSITIONS[source]
