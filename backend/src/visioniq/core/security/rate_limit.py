"""Atomic Redis rate limiting with rolling windows (docs/security.md#rate-limiting).

Each key is a sorted set holding one entry per attempt (member: a random attempt id; score: Redis
server time in ms). A rule allows an attempt while fewer than ``limit`` entries are younger than
``window``. Everything happens in Lua scripts, so Redis (shared by every API process) is the
single point of serialisation:

- ``reserve``: check every rule of the primary path; if all allow, add the attempt to all of them.
  Otherwise try the fallback path the same way. If neither path is available nothing is added and
  the wait is ``min(max(primary waits), max(fallback waits))`` — a path opens only when *all* its
  rules allow, and the client may use whichever path opens first.
- ``reroute``: remove the attempt from its current path and reserve another path, atomically.
- ``release``: remove only this attempt's own entries (never another attempt's).

Identifiers (emails, IPs) never reach Redis: keys are ``<prefix>:<rule>:<HMAC(identifiers)>`` and
script arguments are only the attempt id, limits and windows. Every key has a TTL equal to its
window, so nothing outlives the window even if a process dies mid-attempt. Multi-key scripts
need a single Redis server (not Redis Cluster).
"""

import asyncio
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

from visioniq.core.config import RateLimitSpec
from visioniq.core.errors import RateLimitedError, ServiceUnavailableError
from visioniq.core.logging import get_logger
from visioniq.core.security.keys import hmac_sha256

logger = get_logger(__name__)

DEFAULT_KEY_PREFIX: Final = "viq:rl:v1"
_KEY_DIGEST_HEX_CHARS: Final = 32

# Shared Lua helpers. One TIME call per script: every rule and path is evaluated at one instant.
_LUA_PRELUDE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

-- Wait (ms) until the rule at KEYS[k] (limit/window in ARGV[a], ARGV[a + 1]) allows one more
-- attempt: count - limit + 1 entries must age out, i.e. the entry at rank count - limit.
local function rule_wait(k, a)
  local key, limit, window = KEYS[k], tonumber(ARGV[a]), tonumber(ARGV[a + 1])
  redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
  local count = redis.call('ZCARD', key)
  if count < limit then return 0 end
  local entry = redis.call('ZRANGE', key, count - limit, count - limit, 'WITHSCORES')
  return tonumber(entry[2]) + window - now
end

-- A path opens when all of its rules allow: the maximum wait across its rules.
local function path_wait(first_key, first_arg, n)
  local wait = 0
  for i = 0, n - 1 do
    local w = rule_wait(first_key + i, first_arg + 2 * i)
    if w > wait then wait = w end
  end
  return wait
end

local function add(first_key, first_arg, n, attempt)
  for i = 0, n - 1 do
    redis.call('ZADD', KEYS[first_key + i], now, attempt)
    redis.call('PEXPIRE', KEYS[first_key + i], tonumber(ARGV[first_arg + 2 * i + 1]))
  end
end
"""

# KEYS: primary keys, then fallback keys. ARGV: attempt, n_primary, n_fallback, (limit, window)*.
# Returns {1, 0} primary reserved, {2, 0} fallback reserved, {0, wait_ms} nothing reserved.
RESERVE_SCRIPT: Final = (
    _LUA_PRELUDE
    + """
local attempt, np, nf = ARGV[1], tonumber(ARGV[2]), tonumber(ARGV[3])
local wp = path_wait(1, 4, np)
if wp == 0 then add(1, 4, np, attempt) return {1, 0} end
if nf > 0 then
  local wf = path_wait(np + 1, 4 + 2 * np, nf)
  if wf == 0 then add(np + 1, 4 + 2 * np, nf, attempt) return {2, 0} end
  return {0, math.min(wp, wf)}
end
return {0, wp}
"""
)

# KEYS: current keys, then new-path keys. ARGV: attempt, n_current, n_new, (limit, window)* for new.
# The attempt always leaves its current path; it joins the new path only if all rules allow.
REROUTE_SCRIPT: Final = (
    _LUA_PRELUDE
    + """
local attempt, nc, nn = ARGV[1], tonumber(ARGV[2]), tonumber(ARGV[3])
for i = 1, nc do redis.call('ZREM', KEYS[i], attempt) end
local w = path_wait(nc + 1, 4, nn)
if w == 0 then add(nc + 1, 4, nn, attempt) return {1, 0} end
return {0, w}
"""
)

# ZREM never creates a key; an emptied sorted set is deleted by Redis.
RELEASE_SCRIPT: Final = """
for i = 1, #KEYS do redis.call('ZREM', KEYS[i], ARGV[1]) end
return 1
"""


@dataclass(frozen=True, slots=True)
class RateLimitRule:
    name: str
    spec: RateLimitSpec


@dataclass(frozen=True, slots=True)
class RateLimitKey:
    rule: RateLimitRule
    redis_key: str

    @property
    def log_id(self) -> str:
        """First 8 hex characters of the HMAC: correlates log lines, reveals nothing."""
        return self.redis_key[-_KEY_DIGEST_HEX_CHARS:][:8]


class RateLimitKeys:
    """Builds keys. Every key needs at least one identifier: there are no global keys."""

    def __init__(self, hmac_key: bytes, *, prefix: str = DEFAULT_KEY_PREFIX) -> None:
        self._hmac_key = hmac_key
        self.prefix = prefix

    def key(self, rule: RateLimitRule, *identifiers: str) -> RateLimitKey:
        if not identifiers:
            raise ValueError("a rate-limit key needs an identifier; global keys are not allowed")
        digest = hmac_sha256(
            self._hmac_key,
            b"rate-limit",
            rule.name.encode(),
            *(identifier.encode() for identifier in identifiers),
        )
        return RateLimitKey(
            rule, f"{self.prefix}:{rule.name}:{digest.hex()[:_KEY_DIGEST_HEX_CHARS]}"
        )

    def deployment(self, rule: RateLimitRule) -> RateLimitKey:
        """The single key of a deliberately deployment-wide rule (every client together). A
        separate method, so that a global key is never built by accident with :meth:`key`."""
        return self.key(rule, "deployment")


@dataclass(frozen=True, slots=True)
class Reservation:
    attempt_id: str
    keys: tuple[RateLimitKey, ...]
    used_fallback: bool = False


class RateLimiterUnavailableError(ServiceUnavailableError):
    """Redis could not be reached in time. Callers fail closed."""


class _Script(Protocol):
    async def __call__(
        self, keys: Sequence[str] | None = None, args: Sequence[str | int] | None = None
    ) -> object: ...


def _rule_args(keys: Sequence[RateLimitKey]) -> list[int]:
    args: list[int] = []
    for key in keys:
        args.extend((key.rule.spec.limit, key.rule.spec.window_ms))
    return args


def _parse_result(result: object) -> tuple[int, int]:
    if not isinstance(result, list) or len(result) != 2:
        raise RateLimiterUnavailableError
    status, wait_ms = (int(value) for value in result)
    return status, wait_ms


class RedisRateLimiter:
    def __init__(self, redis: Redis, *, timeout_s: float) -> None:
        self._timeout_s = timeout_s
        self._reserve: _Script = redis.register_script(RESERVE_SCRIPT)
        self._reroute: _Script = redis.register_script(REROUTE_SCRIPT)
        self._release: _Script = redis.register_script(RELEASE_SCRIPT)

    async def reserve(
        self, primary: Sequence[RateLimitKey], fallback: Sequence[RateLimitKey] = ()
    ) -> Reservation:
        """Reserve the primary path, else the fallback path. Raises :class:`RateLimitedError`
        (nothing reserved) or :class:`RateLimiterUnavailableError`."""
        if not primary:
            raise ValueError("a path needs at least one rule")
        attempt_id = secrets.token_hex(16)
        status, wait_ms = _parse_result(
            await self._call(
                self._reserve,
                "reserve",
                keys=[key.redis_key for key in (*primary, *fallback)],
                args=[
                    attempt_id,
                    len(primary),
                    len(fallback),
                    *_rule_args(primary),
                    *_rule_args(fallback),
                ],
            )
        )
        if status == 1:
            return Reservation(attempt_id, tuple(primary))
        if status == 2:
            return Reservation(attempt_id, tuple(fallback), used_fallback=True)
        self._log_blocked((*primary, *fallback), wait_ms)
        raise RateLimitedError(wait_ms)

    async def reroute(self, reservation: Reservation, path: Sequence[RateLimitKey]) -> Reservation:
        """Move the attempt to ``path``. On :class:`RateLimitedError` the attempt holds nothing."""
        if not path:
            raise ValueError("a path needs at least one rule")
        status, wait_ms = _parse_result(
            await self._call(
                self._reroute,
                "reroute",
                keys=[key.redis_key for key in (*reservation.keys, *path)],
                args=[reservation.attempt_id, len(reservation.keys), len(path), *_rule_args(path)],
            )
        )
        if status == 1:
            return Reservation(reservation.attempt_id, tuple(path))
        self._log_blocked(path, wait_ms)
        raise RateLimitedError(wait_ms)

    async def release(self, reservation: Reservation) -> None:
        """Remove this attempt's own entries. Never raises: if Redis is unavailable the entries
        simply expire with their window."""
        if not reservation.keys:
            return
        try:
            await self._call(
                self._release,
                "release",
                keys=[key.redis_key for key in reservation.keys],
                args=[reservation.attempt_id],
            )
        except RateLimiterUnavailableError:
            logger.error(
                "rate_limit_release_failed", rules=[key.rule.name for key in reservation.keys]
            )

    async def _call(
        self, script: _Script, operation: str, *, keys: list[str], args: list[str | int]
    ) -> object:
        try:
            async with asyncio.timeout(self._timeout_s):
                return await script(keys=keys, args=args)
        except (TimeoutError, RedisError, OSError) as exc:
            # The exception text can contain the Redis address; log only its type.
            logger.error(
                "rate_limiter_unavailable", operation=operation, error_type=type(exc).__name__
            )
            raise RateLimiterUnavailableError from exc

    @staticmethod
    def _log_blocked(keys: Sequence[RateLimitKey], wait_ms: int) -> None:
        logger.info(
            "rate_limited",
            rules=[key.rule.name for key in keys],
            key_ids=[key.log_id for key in keys],
            wait_ms=wait_ms,
        )
