"""The API's startup failing part-way (security review F7).

The lifespan registers each resource for cleanup before the next step runs, so a startup that
fails or is cancelled at any step releases everything created so far (in reverse order) and the
app never becomes ready to serve authentication. Nothing here connects to PostgreSQL or Redis:
creating the engine and the Redis client is lazy, and closing them is what is observed.
"""

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fastapi import FastAPI
from redis.asyncio import Redis
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine

from tests.admission_support import CHEAP
from tests.conftest import make_settings
from visioniq import main
from visioniq.core.config import Settings
from visioniq.core.resources import create_redis as real_create_redis
from visioniq.core.security.passwords import PasswordHasher
from visioniq.db.session import create_engine as real_create_engine
from visioniq.modules.identity import resources


class StartupFailedError(Exception):
    pass


class FailingHasher(PasswordHasher):
    """A real hasher whose start() does its work in the worker threads, then fails."""

    def __init__(self, error: BaseException, closed: list[str]) -> None:
        super().__init__(concurrency=2, queue_timeout_s=2.0, parameters=CHEAP)
        self._error = error
        self._closed = closed

    async def start(self) -> None:
        await super().start()  # the worker threads exist and have computed the dummy hash
        raise self._error

    def close(self) -> None:
        super().close()
        self._closed.append("hasher")

    def threads_alive(self) -> int:
        return sum(thread.is_alive() for thread in self._executor._threads)


@dataclass
class Startup:
    """Records what the lifespan created and what it released, in order."""

    released: list[str] = field(default_factory=list)
    engines: list[AsyncEngine] = field(default_factory=list)
    redis_clients: list[Redis] = field(default_factory=list)
    hashers: list[FailingHasher] = field(default_factory=list)


@pytest.fixture
def startup(monkeypatch: pytest.MonkeyPatch) -> Iterator[Startup]:
    record = Startup()

    def on_dispose(_engine: Engine) -> None:
        record.released.append("engine")

    def create_engine(settings: Settings) -> AsyncEngine:
        engine = real_create_engine(settings)
        event.listen(engine.sync_engine, "engine_disposed", on_dispose)
        record.engines.append(engine)
        return engine

    def create_redis(settings: Settings) -> Redis:
        client = real_create_redis(settings)
        real_aclose = client.aclose

        async def aclose(close_connection_pool: bool | None = None) -> None:
            await real_aclose(close_connection_pool)
            record.released.append("redis")

        client.aclose = aclose  # type: ignore[method-assign]
        record.redis_clients.append(client)
        return client

    monkeypatch.setattr(main, "create_engine", create_engine)
    monkeypatch.setattr(main, "create_redis", create_redis)
    yield record
    for engine in record.engines:  # in case a test failed before the lifespan released it
        engine.sync_engine.dispose()


def failing_hasher(monkeypatch: pytest.MonkeyPatch, record: Startup, error: BaseException) -> None:
    def create(settings: Settings) -> FailingHasher:
        hasher = FailingHasher(error, record.released)
        record.hashers.append(hasher)
        return hasher

    monkeypatch.setattr(resources, "create_password_hasher", create)


async def start(app: FastAPI) -> None:
    async with app.router.lifespan_context(app):
        pytest.fail("the app must not start")


async def test_a_failed_hasher_start_releases_everything_in_reverse_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup: Startup
) -> None:
    failing_hasher(monkeypatch, startup, StartupFailedError("hasher could not start"))
    app = main.create_app(make_settings(tmp_path))

    with pytest.raises(StartupFailedError):
        await start(app)

    assert startup.released == ["hasher", "redis", "engine"]
    [hasher] = startup.hashers
    assert hasher.threads_alive() == 0  # worker threads stopped, not leaked
    assert not hasattr(app.state, "auth")  # authentication never became available


async def test_a_cancelled_startup_releases_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup: Startup
) -> None:
    failing_hasher(monkeypatch, startup, asyncio.CancelledError())
    app = main.create_app(make_settings(tmp_path))

    with pytest.raises(asyncio.CancelledError):
        await start(app)

    assert startup.released == ["hasher", "redis", "engine"]
    assert startup.hashers[0].threads_alive() == 0
    assert not hasattr(app.state, "auth")


async def test_a_failure_before_the_hasher_exists_releases_what_was_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup: Startup
) -> None:
    def no_hasher(settings: Settings) -> PasswordHasher:
        raise StartupFailedError("hasher could not be created")

    monkeypatch.setattr(resources, "create_password_hasher", no_hasher)
    app = main.create_app(make_settings(tmp_path))

    with pytest.raises(StartupFailedError):
        await start(app)

    assert startup.released == ["redis", "engine"]


async def test_a_failure_creating_redis_releases_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup: Startup
) -> None:
    def no_redis(settings: Settings) -> Redis:
        raise StartupFailedError("redis client could not be created")

    monkeypatch.setattr(main, "create_redis", no_redis)
    app = main.create_app(make_settings(tmp_path))

    with pytest.raises(StartupFailedError):
        await start(app)

    assert startup.released == ["engine"]
    assert not hasattr(app.state, "resources")


async def test_a_normal_start_and_stop_releases_everything_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup: Startup
) -> None:
    """The control case: the same spies see one clean release of each resource."""
    hashers: list[PasswordHasher] = []

    def cheap(settings: Settings) -> PasswordHasher:
        hasher = PasswordHasher(concurrency=2, queue_timeout_s=2.0, parameters=CHEAP)
        hashers.append(hasher)
        return hasher

    monkeypatch.setattr(resources, "create_password_hasher", cheap)
    app = main.create_app(make_settings(tmp_path))

    async with app.router.lifespan_context(app):
        assert app.state.auth.hasher.is_ready
        assert startup.released == []

    assert startup.released == ["redis", "engine"]  # the hasher is closed by its own callback
    assert sum(thread.is_alive() for thread in hashers[0]._executor._threads) == 0
