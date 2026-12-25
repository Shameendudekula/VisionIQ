"""Long-lived resources owned by the API process (created in the app lifespan)."""

from dataclasses import dataclass

from redis.asyncio import BlockingConnectionPool, Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from visioniq.core.config import Settings

REDIS_MAX_CONNECTIONS = 100


@dataclass(frozen=True, slots=True)
class AppResources:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis


def create_redis(settings: Settings) -> Redis:
    """One pooled client per process.

    The pool *blocks* when all connections are busy: a caller waits for a free connection
    (bounded by its own timeout, e.g. the rate limiter's) instead of failing at once. redis-py's
    default pool raises ``MaxConnectionsError`` immediately, which would turn a burst of more than
    100 concurrent logins into 503s while Redis is perfectly healthy.
    """
    pool = BlockingConnectionPool.from_url(
        str(settings.redis_url),
        max_connections=REDIS_MAX_CONNECTIONS,
        timeout=settings.health_check_timeout_s,
        socket_connect_timeout=settings.health_check_timeout_s,
        socket_timeout=settings.health_check_timeout_s,
        health_check_interval=30,
    )
    return Redis.from_pool(pool)
