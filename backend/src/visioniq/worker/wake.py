"""Wake requests for an ML runtime that scales to zero (``VISIONIQ_ML_ON_DEMAND``).

The platform's autoscaler watches one Redis list (``VISIONIQ_ML_WAKE_KEY``, KEDA ``redis``
scaler): while it is non-empty, one ML replica is kept. A request is idempotent (the list never
holds more than one item) and **expires** after ``VISIONIQ_ML_IDLE_S``. The running ML runtime
renews it only while it has work (queued or unacknowledged Celery messages, open camera sessions),
so an idle runtime is released on its own and a request nobody serves cannot keep a replica, and
its cost, running for ever. The autoscaler's cool-down then adds its own grace period.

A wake request is only a hint. Work is never lost if one is missed: a job stays queued in
PostgreSQL and the relay's sweep sends it (and a fresh wake request) again.
"""

import os
import time
from pathlib import Path
from typing import Final

from redis import Redis
from redis.asyncio import Redis as AsyncRedis

THROTTLE_SUFFIX: Final = ":recent"
_THROTTLE_S: Final = 15  # the API writes at most one wake request per 15 s
_TOUCH_EVERY_S: Final = 2.0
_last_touch = 0.0


def touch_activity(path: Path | None = None) -> None:
    """Record that this ML process just did work (local file; no Redis). Throttled."""
    global _last_touch
    now = time.monotonic()
    if now - _last_touch < _TOUCH_EVERY_S:
        return
    if path is None:
        from visioniq.core.config import get_worker_settings

        path = get_worker_settings().ml_activity_file
    try:
        path.touch()
        os.utime(path)
    except OSError:
        return
    _last_touch = now


def activity_age_s(path: Path) -> float:
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return float("inf")


def request_wake(redis: Redis, key: str, ttl_s: int) -> None:
    pipe = redis.pipeline(transaction=False)
    pipe.rpush(key, "1")
    pipe.ltrim(key, -1, -1)
    pipe.expire(key, ttl_s)
    pipe.execute()


async def request_wake_async(redis: AsyncRedis, key: str, ttl_s: int) -> bool:
    """From the API: throttled, so a burst of page loads costs one write. True if written."""
    if not await redis.set(key + THROTTLE_SUFFIX, "1", nx=True, ex=_THROTTLE_S):
        return False
    pipe = redis.pipeline(transaction=False)
    pipe.rpush(key, "1")
    pipe.ltrim(key, -1, -1)
    pipe.expire(key, ttl_s)
    await pipe.execute()
    return True


async def wake_pending(redis: AsyncRedis, key: str) -> bool:
    return bool(await redis.exists(key))
