"""Deployment-wide safeguards for a hosted demo (docs/cloud-deployment.md#safeguards).

Every one is off by default, so a local Docker Compose stack behaves exactly as before; a cloud
deployment switches them on with environment variables. They bound what the deployment can be
made to spend, not what one user may do (the per-user and per-workspace limits do that):

- ``VISIONIQ_INFERENCE_PAUSED``: refuse new analysis jobs, model fits and live sessions, and never
  wake the inference runtime. Sign-in, uploads, history and downloads keep working.
- ``VISIONIQ_MAX_ACTIVE_JOBS_TOTAL``: unfinished jobs (queued, running, cancelling) across every
  workspace: the queue's capacity.
- ``VISIONIQ_MONTHLY_JOB_BUDGET``: jobs created per calendar month (UTC) across the deployment.
- ``VISIONIQ_LIVE_MONTHLY_BUDGET_S`` / ``VISIONIQ_LIVE_USER_MONTHLY_BUDGET_S``: live-camera seconds
  per calendar month (UTC), for the deployment and per user, charged while a session runs.
- ``VISIONIQ_ML_MONTHLY_RUNTIME_BUDGET_S``: seconds the on-demand inference runtime may run per
  calendar month (UTC), idle tails included, counted by the runtime while it is up. When used,
  wake-ups stop and new jobs, fits and live sessions are refused until the month ends. This is
  the bound on what any number of wake-ups, by anyone signed in, can cost.
- ``VISIONIQ_LIVE_MAX_SESSIONS_TOTAL``: live sessions open at once across the deployment.
- ``VISIONIQ_LIVE_HTTP_ENABLED`` false: the per-frame HTTP endpoint is refused (every camera mode
  then runs over the WebSocket, where the live limits apply).
- ``VISIONIQ_API_REQUESTS_PER_MINUTE``: requests per client address per minute, counted in the
  API process (no Redis commands; the cloud API runs as one replica).

Refusals carry a stable ``code`` and a message written for the person using the app.
"""

import time
from collections import OrderedDict
from collections.abc import Awaitable
from datetime import UTC, datetime
from typing import Any, Final, cast

from redis.exceptions import RedisError
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.types import ASGIApp, Receive, Scope, Send

from visioniq.core.config import Settings
from visioniq.core.errors import (
    AppError,
    ServiceUnavailableError,
    error_response,
    request_id_from_scope_state,
)
from visioniq.core.logging import get_logger
from visioniq.core.security.client_address import (
    EdgeProxy,
    TrustedProxies,
    resolve_client_address,
)

logger = get_logger(__name__)

PAUSED_MESSAGE: Final = (
    "Inference is paused on this deployment. Your account, uploads and saved results still work."
)
RUNTIME_ALLOWANCE_MESSAGE: Final = (
    "This demo deployment has used its inference time for the month. Your account, uploads "
    "and saved results still work; inference resumes on the first day of next month (UTC)."
)
LIVE_USAGE_PREFIX: Final = "visioniq:usage:live:"
LIVE_ALL_SESSIONS_KEY: Final = "visioniq:live:all"
RUNTIME_USAGE_PREFIX: Final = "visioniq:usage:ml-runtime:"
_USAGE_TTL_S: Final = 40 * 24 * 60 * 60  # a month's counters outlive the month, then expire
_JOBS_LOCK_KEY: Final = 0x5649_514A  # "VIQJ": the deployment-wide job limits


class InferencePausedError(AppError):
    status_code = 503
    code = "inference_paused"
    message = PAUSED_MESSAGE


class QueueFullError(AppError):
    status_code = 503
    code = "queue_full"
    message = "The analysis queue is full right now. Please try again in a few minutes."

    def __init__(self) -> None:
        super().__init__(headers={"Retry-After": "120"})


class MonthlyAllowanceError(AppError):
    status_code = 429
    code = "monthly_allowance_used"
    message = (
        "This demo deployment has used its analysis allowance for the month. "
        "It resets on the first day of next month (UTC)."
    )


class RuntimeAllowanceError(AppError):
    status_code = 429
    code = "runtime_allowance_used"
    message = RUNTIME_ALLOWANCE_MESSAGE


class LiveTransportError(AppError):
    status_code = 409
    code = "live_transport"
    message = "This deployment runs the live camera over a WebSocket session. Reload the page."


def month_start(now: datetime) -> datetime:
    return now.astimezone(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def month_key(now: datetime) -> str:
    return now.astimezone(UTC).strftime("%Y-%m")


async def check_job_capacity(
    session: AsyncSession, settings: Settings, *, now: datetime | None = None
) -> None:
    """Refuse a new job when inference is paused, the deployment's queue is full, or its monthly
    allowance is used. Call before inserting the job (and after the per-workspace limit)."""
    if settings.inference_paused:
        raise InferencePausedError
    if settings.max_active_jobs_total is None and settings.monthly_job_budget is None:
        return
    from visioniq.modules.analysis.models import AnalysisJob
    from visioniq.modules.analysis.states import UNFINISHED

    # Serialise submissions across workspaces until this transaction ends (the caller commits the
    # new job), so concurrent submissions cannot overshoot a deployment-wide limit.
    await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _JOBS_LOCK_KEY})
    if settings.max_active_jobs_total is not None:
        active = await session.scalar(
            select(func.count())
            .select_from(AnalysisJob)
            .where(AnalysisJob.status.in_([s.value for s in UNFINISHED]))
        )
        if (active or 0) >= settings.max_active_jobs_total:
            logger.warning("job_refused", reason="queue_full", active=active)
            raise QueueFullError
    if settings.monthly_job_budget is not None:
        created = await session.scalar(
            select(func.count())
            .select_from(AnalysisJob)
            .where(AnalysisJob.created_at >= month_start(now or datetime.now(UTC)))
        )
        if (created or 0) >= settings.monthly_job_budget:
            logger.warning("job_refused", reason="monthly_allowance", created=created)
            raise MonthlyAllowanceError


# Adds the seconds to the deployment's and the user's monthly counters and returns both totals.
CHARGE_LIVE_SCRIPT: Final = """
local total = redis.call('INCRBY', KEYS[1], ARGV[1])
local mine = redis.call('INCRBY', KEYS[2], ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[2])
redis.call('EXPIRE', KEYS[2], ARGV[2])
return {total, mine}
"""


def live_usage_keys(user_id: object, now: datetime) -> list[str]:
    month = month_key(now)
    return [f"{LIVE_USAGE_PREFIX}{month}", f"{LIVE_USAGE_PREFIX}{month}:{user_id}"]


def live_budget_enabled(settings: Settings) -> bool:
    return (
        settings.live_monthly_budget_s is not None
        or settings.live_user_monthly_budget_s is not None
    )


LIVE_ALLOWANCE_USED: Final = "live_allowance_used"  # the deployment's monthly allowance
LIVE_USER_ALLOWANCE_USED: Final = "live_user_allowance_used"  # this user's monthly allowance


def live_budget_exhausted(settings: Settings, total: int, mine: int) -> str | None:
    if settings.live_monthly_budget_s is not None and total >= settings.live_monthly_budget_s:
        return LIVE_ALLOWANCE_USED
    if (
        settings.live_user_monthly_budget_s is not None
        and mine >= settings.live_user_monthly_budget_s
    ):
        return LIVE_USER_ALLOWANCE_USED
    return None


async def charge_live(
    redis: Any, settings: Settings, user_id: object, seconds: int, *, now: datetime | None = None
) -> str | None:
    """Charge ``seconds`` of live camera (0 only reads); the exhausted allowance's code, or None
    while both allowances have time left. One Redis command (a script); none at all when no live
    allowance is configured."""
    if not live_budget_enabled(settings):
        return None
    keys = live_usage_keys(user_id, now or datetime.now(UTC))
    total, mine = await cast(
        Awaitable[list[int]],
        redis.eval(CHARGE_LIVE_SCRIPT, 2, *keys, max(0, int(seconds)), _USAGE_TTL_S),
    )
    return live_budget_exhausted(settings, int(total), int(mine))


def runtime_usage_key(now: datetime) -> str:
    return RUNTIME_USAGE_PREFIX + month_key(now)


async def runtime_allowance_used(
    redis: Any, settings: Settings, *, now: datetime | None = None
) -> bool:
    """True when the ML runtime has used its monthly time. One GET; none when no budget is set.
    A Redis failure is raised: callers that refuse work refuse it (fail closed)."""
    budget = settings.ml_monthly_runtime_budget_s
    if budget is None:
        return False
    used = await cast(Awaitable[Any], redis.get(runtime_usage_key(now or datetime.now(UTC))))
    return int(used or 0) >= budget


async def check_runtime_allowance(redis: Any, settings: Settings) -> None:
    """Refuse new inference work once the runtime's monthly time is used (or Redis cannot say)."""
    if settings.ml_monthly_runtime_budget_s is None:
        return
    try:
        used = await runtime_allowance_used(redis, settings)
    except (OSError, TimeoutError, ConnectionError, RedisError):
        raise ServiceUnavailableError from None
    if used:
        logger.warning("work_refused", reason="runtime_allowance")
        raise RuntimeAllowanceError


def runtime_budget_left_sync(
    redis: Any, settings: Settings, *, now: datetime | None = None
) -> bool:
    """Synchronous form for the relay's waker: False once the monthly runtime time is used."""
    budget = settings.ml_monthly_runtime_budget_s
    if budget is None:
        return True
    return int(redis.get(runtime_usage_key(now or datetime.now(UTC))) or 0) < budget


def record_runtime(
    redis: Any, settings: Settings, seconds: float, *, now: datetime | None = None
) -> bool:
    """From the running ML runtime: add ``seconds`` of uptime to this month's counter (one
    pipelined INCRBY + EXPIRE). True while time is left. Nothing is sent when no budget is set."""
    budget = settings.ml_monthly_runtime_budget_s
    if budget is None:
        return True
    key = runtime_usage_key(now or datetime.now(UTC))
    pipe = redis.pipeline(transaction=False)
    pipe.incrby(key, max(0, round(seconds)))
    pipe.expire(key, _USAGE_TTL_S)
    used, _ = pipe.execute()
    return int(used) < budget


class ClientRateLimitMiddleware:
    """At most ``per_minute`` HTTP requests per client address per minute (a token bucket per
    address, refilled continuously; bursts up to the same number). In memory: correct for one API
    replica, which is how the cloud deployment runs. Requests whose address cannot be established
    (local development, health probes) are not limited here; the per-account limits still apply.
    """

    MAX_CLIENTS: Final = 10_000

    def __init__(
        self,
        app: ASGIApp,
        *,
        per_minute: int,
        trusted: TrustedProxies,
        edge: EdgeProxy | None,
        clock: Any = time.monotonic,
    ) -> None:
        self.app = app
        self._rate = per_minute / 60.0
        self._burst = float(per_minute)
        self._trusted = trusted
        self._edge = edge
        self._clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def _take(self, client: str) -> float:
        """0 if the request may proceed, else the seconds until it could."""
        now = self._clock()
        tokens, last = self._buckets.pop(client, (self._burst, now))
        tokens = min(self._burst, tokens + (now - last) * self._rate)
        wait = 0.0
        if tokens >= 1:
            tokens -= 1
        else:
            wait = (1 - tokens) / self._rate
        self._buckets[client] = (tokens, now)
        while len(self._buckets) > self.MAX_CLIENTS:
            self._buckets.popitem(last=False)
        return wait

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].startswith("/api/v1/health"):
            await self.app(scope, receive, send)
            return
        client = resolve_client_address(scope, self._trusted, self._edge).rate_limit_identity
        wait = self._take(client) if client is not None else 0.0
        if wait <= 0:
            await self.app(scope, receive, send)
            return
        retry = max(1, int(wait + 0.999))
        logger.info("client_rate_limited", path=scope["path"])
        response = error_response(
            status_code=429,
            code="rate_limited",
            message="Too many requests. Please wait a moment and try again.",
            request_id=request_id_from_scope_state(scope.get("state")),
        )
        response.headers["Retry-After"] = str(retry)
        await response(scope, receive, send)
