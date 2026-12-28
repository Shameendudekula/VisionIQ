"""Authentication resources owned by the API process, created in the app lifespan.

:func:`create_auth_resources` starts the password hasher (``await hasher.start()``, which
prepares the dummy hash in a worker thread) before :class:`AuthAdmission` exists, so no login,
registration or verification can be served before initialisation has succeeded. Each resource is
registered for cleanup on the caller's exit stack *before* the next step runs, so a startup that
fails or is cancelled part-way still releases everything created so far. The notifier and the
Celery worker never create these resources.
"""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

from redis.asyncio import Redis

from visioniq.core.config import Settings
from visioniq.core.logging import get_logger
from visioniq.core.security.client_address import EdgeProxy, TrustedProxies
from visioniq.core.security.cookies import CookiePolicy
from visioniq.core.security.keys import SecurityKeys
from visioniq.core.security.password_policy import default_password_policy
from visioniq.core.security.passwords import PasswordHasher, create_password_hasher
from visioniq.core.security.rate_limit import RateLimitKeys, RedisRateLimiter
from visioniq.modules.identity.admission import (
    AuthAdmission,
    LoginRules,
    RegistrationRules,
    VerificationRules,
)

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AuthResources:
    hasher: PasswordHasher
    admission: AuthAdmission
    cookie_policy: CookiePolicy
    security_keys: SecurityKeys
    trusted_proxies: TrustedProxies
    edge_proxy: EdgeProxy = field(default_factory=lambda: EdgeProxy(None))


async def create_auth_resources(
    settings: Settings, *, redis: Redis, security_keys: SecurityKeys, stack: AsyncExitStack
) -> AuthResources:
    hasher = create_password_hasher(settings)
    # Registered before start(): a failed or cancelled start still stops the worker threads.
    stack.push_async_callback(asyncio.to_thread, hasher.close)
    await hasher.start()
    admission = AuthAdmission(
        environment=settings.environment,
        login_rules=LoginRules.from_settings(settings),
        registration_rules=RegistrationRules.from_settings(settings),
        verification_rules=VerificationRules.from_settings(settings),
        limiter=RedisRateLimiter(redis, timeout_s=settings.rate_limit_timeout_s),
        rate_limit_keys=RateLimitKeys(security_keys.rate_limit),
        security_keys=security_keys,
        hasher=hasher,
    )
    if len(default_password_policy().blocklist) == 0:
        # Deliberate until a verified list is approved (gate U4); see password_policy.py.
        logger.warning("password_blocklist_empty")
    return AuthResources(
        hasher=hasher,
        admission=admission,
        cookie_policy=CookiePolicy.from_settings(settings),
        security_keys=security_keys,
        trusted_proxies=TrustedProxies(settings.trusted_proxies),
        edge_proxy=EdgeProxy(
            settings.edge_proxy_secret.get_secret_value() if settings.edge_proxy_secret else None
        ),
    )
