"""Process-wide resources of live detection (created in the API's lifespan).

Live sessions block on their reply lists (up to :data:`OPEN_TIMEOUT_S` while a model loads), so
they get their **own** Redis pool, with a socket timeout above that wait. The application's pool
keeps its short timeouts for rate limiting and status reads.
"""

from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Final

from redis.asyncio import BlockingConnectionPool, Redis

from visioniq.core.config import Settings

OPEN_TIMEOUT_S: Final = 60.0  # a cold worker loads the model before answering ``open``
MAX_CONNECTIONS: Final = 256  # one per camera session waiting for a reply, plus slot updates

# Atomically: forget expired slots, refuse beyond the limit, else take a slot. A slot expires on
# its own (score = expiry time) if the API process dies without releasing it.
_ACQUIRE_SLOT = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[3]) then
  return 0
end
redis.call('ZADD', KEYS[1], ARGV[2], ARGV[4])
redis.call('EXPIRE', KEYS[1], ARGV[5])
return 1
"""


@dataclass(frozen=True, slots=True)
class LiveResources:
    redis: Redis
    acquire_slot: Any  # redis.commands.core.AsyncScript


def create_live_resources(settings: Settings, stack: AsyncExitStack) -> LiveResources:
    pool = BlockingConnectionPool.from_url(
        str(settings.redis_url),
        max_connections=MAX_CONNECTIONS,
        timeout=5,
        socket_connect_timeout=settings.health_check_timeout_s,
        socket_timeout=OPEN_TIMEOUT_S + 10,
        health_check_interval=30,
    )
    redis = Redis.from_pool(pool)  # closing the client closes the pool
    stack.push_async_callback(redis.aclose)
    return LiveResources(redis=redis, acquire_slot=redis.register_script(_ACQUIRE_SLOT))
