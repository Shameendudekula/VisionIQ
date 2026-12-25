"""Shared helpers for the login/registration admission tests (real Redis, cheap Argon2)."""

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from ipaddress import IPv4Address
from pathlib import Path

import argon2
from argon2 import Type
from redis.asyncio import Redis

from tests.conftest import TEST_SECRET_KEY, make_settings
from visioniq.core.config import Environment, Settings
from visioniq.core.ids import uuid7
from visioniq.core.security.client_address import ClientAddress, ClientIpUnavailable
from visioniq.core.security.keys import SecurityKeys
from visioniq.core.security.passwords import Argon2Parameters, PasswordHasher, prepare_password
from visioniq.core.security.rate_limit import RateLimitKeys, RedisRateLimiter
from visioniq.modules.identity.admission import (
    AuthAdmission,
    LoginOutcome,
    LoginRules,
    RegistrationRules,
    UserCredentials,
    VerificationRules,
)

CHEAP = Argon2Parameters(time_cost=1, memory_cost_kib=8, parallelism=1, salt_len=16, hash_len=32)
NOW = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
PASSWORD = "correct horse battery staple"
SECURITY_KEYS = SecurityKeys.from_master_key(TEST_SECRET_KEY.encode())
NO_IP = ClientAddress(None, ClientIpUnavailable.NO_TRUSTED_PROXY)
_cheap_sync = argon2.PasswordHasher(
    time_cost=CHEAP.time_cost,
    memory_cost=CHEAP.memory_cost_kib,
    parallelism=CHEAP.parallelism,
    hash_len=CHEAP.hash_len,
    salt_len=CHEAP.salt_len,
    type=Type.ID,
)


def client_ip(n: int) -> ClientAddress:
    """A distinct, reliable client address per ``n``."""
    return ClientAddress(IPv4Address(f"198.51.{n // 250}.{n % 250 + 1}"))


def make_user(password: str = PASSWORD, *, active: bool = True) -> UserCredentials:
    return UserCredentials(
        id=uuid7(),
        password_hash=_cheap_sync.hash(prepare_password(password)),
        is_active=active,
        email_verified=True,
    )


class _CountingExecutor:
    """Wraps the hasher's thread pool and counts submissions, i.e. operations that started."""

    def __init__(self, inner: ThreadPoolExecutor, hasher: "CountingHasher") -> None:
        self._inner = inner
        self._hasher = hasher

    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> object:
        future = self._inner.submit(fn, *args, **kwargs)
        self._hasher.started += 1
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self._inner.shutdown(wait=wait, cancel_futures=cancel_futures)


class CountingHasher(PasswordHasher):
    """Counts password operations whose work was actually submitted to a worker thread."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.started = 0
        self._executor = _CountingExecutor(self._executor, self)  # type: ignore[assignment]


@dataclass
class Env:
    admission: AuthAdmission
    hasher: CountingHasher
    limiter: RedisRateLimiter
    redis: Redis
    keys: RateLimitKeys
    lookups: int = 0
    inserts: int = 0
    outcomes: list[LoginOutcome] = field(default_factory=list)

    async def rule_members(self, rule: str) -> set[bytes]:
        members: set[bytes] = set()
        async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:{rule}:*"):
            members |= {m for m in await self.redis.zrange(key, 0, -1) if isinstance(m, bytes)}
        return members

    async def rule_entries(self, rule: str) -> int:
        return len(await self.rule_members(rule))

    async def all_keys(self) -> list[str]:
        return [k.decode() async for k in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]

    async def rule_names(self) -> list[str]:
        """Rule names of all keys (``<prefix>:<rule>:<hmac>``; rule names contain colons)."""
        start = len(self.keys.prefix) + 1
        return sorted(key[start:].rsplit(":", 1)[0] for key in await self.all_keys())


async def build_env(
    redis: Redis,
    namespace: str,
    *,
    environment: Environment = Environment.TEST,
    settings: Settings | None = None,
    concurrency: int = 4,
    queue_timeout_s: float = 2.0,
    limiter: RedisRateLimiter | None = None,
) -> Env:
    settings = settings or make_settings(Path("unused"))
    hasher = CountingHasher(
        concurrency=concurrency, queue_timeout_s=queue_timeout_s, parameters=CHEAP
    )
    await hasher.start()  # application lifecycle: prepare the dummy hash before any login
    hasher.started = 0  # count only operations performed by the tests themselves
    limiter = limiter or RedisRateLimiter(redis, timeout_s=2)
    keys = RateLimitKeys(SECURITY_KEYS.rate_limit, prefix=f"{namespace}:rl:v1")
    admission = AuthAdmission(
        environment=environment,
        login_rules=LoginRules.from_settings(settings),
        registration_rules=RegistrationRules.from_settings(settings),
        verification_rules=VerificationRules.from_settings(settings),
        limiter=limiter,
        rate_limit_keys=keys,
        security_keys=SECURITY_KEYS,
        hasher=hasher,
        clock=lambda: NOW,
    )
    return Env(admission=admission, hasher=hasher, limiter=limiter, redis=redis, keys=keys)


class BlockingArgon2:
    """Stands in for argon2.PasswordHasher: each call blocks its worker thread until released."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.running = 0
        self.finished = 0

    def _work(self) -> None:
        with self.lock:
            self.running += 1
        self.release.wait(timeout=10)
        with self.lock:
            self.running -= 1
            self.finished += 1

    def hash(self, password: bytes) -> str:
        self._work()
        return "$argon2id$v=19$m=8,t=1,p=1$fake$fake"

    def verify(self, password_hash: str, password: bytes) -> bool:
        self._work()
        return False

    def check_needs_rehash(self, password_hash: str) -> bool:
        return False


async def wait_until(condition: Callable[[], bool], timeout_s: float = 2.0) -> None:
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110 - polls state changed by worker threads
            await asyncio.sleep(0.005)


class RecordingArgon2:
    """Delegates to the real argon2 hasher and records each call and the thread it ran on."""

    def __init__(self, inner: object) -> None:
        self._inner = inner
        self.calls: list[tuple[str, str]] = []

    def hash(self, password: bytes) -> str:
        self.calls.append(("hash", threading.current_thread().name))
        return self._inner.hash(password)  # type: ignore[attr-defined, no-any-return]

    def verify(self, password_hash: str, password: bytes) -> bool:
        self.calls.append(("verify", threading.current_thread().name))
        return self._inner.verify(password_hash, password)  # type: ignore[attr-defined, no-any-return]

    def check_needs_rehash(self, password_hash: str) -> bool:
        return self._inner.check_needs_rehash(password_hash)  # type: ignore[attr-defined, no-any-return]
