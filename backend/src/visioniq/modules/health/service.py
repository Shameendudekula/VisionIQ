"""Readiness checks for the API's dependencies."""

import asyncio
import tempfile
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from visioniq import __version__
from visioniq.core.logging import get_logger
from visioniq.modules.health.schemas import CheckStatus, ComponentCheck, ReadinessResponse

logger = get_logger(__name__)

Check = Callable[[], Awaitable[None]]


async def run_check(name: str, check: Check, timeout_s: float) -> ComponentCheck:
    """Run one check with a timeout. Failures are logged in full but reported generically."""
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            await check()
    except TimeoutError:
        logger.warning("readiness_check_timed_out", check=name, timeout_s=timeout_s)
        return ComponentCheck(status=CheckStatus.ERROR, detail="timed out")
    except Exception:
        logger.warning("readiness_check_failed", check=name, exc_info=True)
        return ComponentCheck(status=CheckStatus.ERROR, detail="unavailable")
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return ComponentCheck(status=CheckStatus.OK, latency_ms=latency_ms)


def probe_directory_writable(path: Path) -> None:
    """Raise if a file cannot be created and removed in ``path``."""
    if not path.is_dir():
        raise NotADirectoryError(path)
    with tempfile.NamedTemporaryFile(dir=path, prefix=".readiness-", delete=True) as handle:
        handle.write(b"ok")
        handle.flush()


class ReadinessService:
    def __init__(
        self, *, engine: AsyncEngine, redis: Redis, media_root: Path, timeout_s: float
    ) -> None:
        self._engine = engine
        self._redis = redis
        self._media_root = media_root
        self._timeout_s = timeout_s

    async def _check_database(self) -> None:
        async with self._engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

    async def _check_redis(self) -> None:
        await self._redis.ping()

    async def _check_storage(self) -> None:
        await asyncio.to_thread(probe_directory_writable, self._media_root)

    async def check(self) -> ReadinessResponse:
        checks: dict[str, Check] = {
            "database": self._check_database,
            "redis": self._check_redis,
            "storage": self._check_storage,
        }
        results = await asyncio.gather(
            *(run_check(name, fn, self._timeout_s) for name, fn in checks.items())
        )
        by_name = dict(zip(checks, results, strict=True))
        healthy = all(result.status is CheckStatus.OK for result in results)
        return ReadinessResponse(
            status="ok" if healthy else "unavailable",
            version=__version__,
            checked_at=datetime.now(UTC),
            checks=by_name,
        )
