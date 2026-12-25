import json
import logging
import os
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast
from urllib.parse import urlsplit

import httpx
import pytest
import structlog
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from pydantic import PostgresDsn, RedisDsn, SecretStr
from redis.asyncio import Redis
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.core.config import Environment, NotifierSettings, Settings
from visioniq.core.logging import configure_logging
from visioniq.core.resources import create_redis
from visioniq.db.session import create_engine, create_session_factory
from visioniq.main import create_app

if TYPE_CHECKING:
    from sqlalchemy.orm import Session, sessionmaker

    from tests.analysis_support import World
    from tests.auth_support import AuthApp

BACKEND_ROOT = Path(__file__).resolve().parents[1]

# Run timestamps and host-suspend notes in every report (security review F12/F13); pytester
# tests that plugin in a separate pytest process.
pytest_plugins = ["tests.support.run_clock", "pytester"]

TEST_DATABASE_URL = os.environ.get(
    "VISIONIQ_TEST_DATABASE_URL", "postgresql+psycopg://localhost:5432/visioniq_test"
)
TEST_REDIS_URL = os.environ.get("VISIONIQ_TEST_REDIS_URL", "redis://localhost:6379/15")

# Settings loaded from the environment during tests get the test database explicitly. Some test
# modules import `visioniq.worker.app`, which loads the worker settings at import time; without
# this, they would take the database URL from a developer's backend/.env (an environment
# variable takes precedence over the .env file). Set here, before any test module is imported.
# Tests of a missing URL remove it themselves.
if not (make_url(TEST_DATABASE_URL).database or "").endswith("_test"):
    raise RuntimeError("VISIONIQ_TEST_DATABASE_URL must name a database ending in '_test'")
os.environ["VISIONIQ_DATABASE_URL"] = TEST_DATABASE_URL

# An address where nothing listens: used to simulate unavailable dependencies.
UNREACHABLE_DATABASE_URL = "postgresql+psycopg://127.0.0.1:1/visioniq_test"
UNREACHABLE_REDIS_URL = "redis://127.0.0.1:1/0"

# A test-only key (never used outside tests); production keys come from the environment.
TEST_SECRET_KEY = "test-only-secret-key-0123456789-abcdefghijklmnop"
ALLOWED_ORIGIN = "http://localhost:3000"  # the default VISIONIQ_CORS_ORIGINS
SAME_ORIGIN = {"Origin": ALLOWED_ORIGIN}
TEST_TRUSTED_PROXY = "10.0.0.10"
# A sender on a non-reserved domain, as production requires (no email is ever sent to or from
# it: production-mode tests only validate settings or use the in-memory sender).
TEST_PRODUCTION_SENDER = "VisionIQ <no-reply@notify.visioniq-selfhosted.net>"

# What production additionally requires (Settings._validate_production).
# What the API (``Settings``) additionally requires in production. Nothing email-related: the
# API never sends email.
PRODUCTION_OVERRIDES: dict[str, object] = {
    "environment": Environment.PRODUCTION,
    "cors_origins": ["https://app.example.test"],
    "trusted_proxies": [TEST_TRUSTED_PROXY],
}

# What the notifier (``NotifierSettings``) requires in production. No secret key, proxies or
# CORS origins: the notifier uses none of them.
NOTIFIER_PRODUCTION_OVERRIDES: dict[str, object] = {
    "environment": Environment.PRODUCTION,
    "public_app_url": "https://app.example.test",
    "email_backend": "smtp",
    "smtp_host": "smtp.example.test",
    "smtp_security": "starttls",
    "email_from": TEST_PRODUCTION_SENDER,
}


@pytest.fixture
def database_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests that build settings from environment variables: the database URL is required
    and has no default (Step 0), so give it the test database explicitly."""
    monkeypatch.setenv("VISIONIQ_DATABASE_URL", TEST_DATABASE_URL)


def build_settings[S: Settings](
    settings_class: type[S], media_root: Path, **overrides: object
) -> S:
    """Explicit test settings of any process class — never the developer's .env file."""
    values: dict[str, object] = {
        "environment": Environment.TEST,
        "database_url": PostgresDsn(TEST_DATABASE_URL),
        "redis_url": RedisDsn(TEST_REDIS_URL),
        "media_root": media_root,
        # Per test (a sibling of the media root), never backend/var/.
        "notifier_heartbeat_file": media_root.with_name(
            f"{media_root.name}-notifier-heartbeat.json"
        ),
        "maintenance_heartbeat_file": media_root.with_name(
            f"{media_root.name}-maintenance-heartbeat.json"
        ),
        "log_level": "WARNING",
        "health_check_timeout_s": 2.0,
        "secret_key": SecretStr(TEST_SECRET_KEY),
    }
    values.update(overrides)
    return settings_class(_env_file=None, **values)  # type: ignore[arg-type]


def make_settings(media_root: Path, **overrides: object) -> Settings:
    """The API's test settings."""
    return build_settings(Settings, media_root, **overrides)


def make_production_settings(media_root: Path, **overrides: object) -> Settings:
    return make_settings(media_root, **{**PRODUCTION_OVERRIDES, **overrides})


def make_notifier_settings(media_root: Path, **overrides: object) -> NotifierSettings:
    """The notifier's test settings: never given the master secret."""
    return build_settings(NotifierSettings, media_root, **{"secret_key": None, **overrides})


def make_notifier_production_settings(media_root: Path, **overrides: object) -> NotifierSettings:
    return make_notifier_settings(media_root, **{**NOTIFIER_PRODUCTION_OVERRIDES, **overrides})


@asynccontextmanager
async def running_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """Run the app's lifespan and yield an in-process HTTP client."""
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


@pytest.fixture
def media_root(tmp_path: Path) -> Path:
    return tmp_path / "media"


@pytest.fixture
def settings(media_root: Path) -> Settings:
    return make_settings(media_root)


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with running_client(app) as http_client:
        yield http_client


# ── Database fixtures ─────────────────────────────────────────


def assert_is_test_database(url: str) -> None:
    """Integration tests write to the database; never let them touch a non-test database."""
    name = make_url(url).database or ""
    if not name.endswith("_test"):
        raise RuntimeError(
            f"Refusing to run database tests against {name!r}: the name must end with '_test'. "
            "Set VISIONIQ_TEST_DATABASE_URL to a dedicated test database."
        )


def alembic_config(database_url: str) -> Config:
    config = Config(str(BACKEND_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    config.attributes["configure_logger"] = False  # keep pytest's logging setup intact
    return config


@pytest.fixture(scope="session")
def migrated_database_url() -> str:
    """Bring the test database to the latest revision once per test session.

    Uses the real Alembic migrations (not ``metadata.create_all``), so every database test also
    exercises the migration that production will run.
    """
    assert_is_test_database(TEST_DATABASE_URL)
    command.upgrade(alembic_config(TEST_DATABASE_URL), "head")
    return TEST_DATABASE_URL


@pytest.fixture
async def db_session(migrated_database_url: str, tmp_path: Path) -> AsyncIterator[AsyncSession]:
    """An ``AsyncSession`` whose work is always rolled back.

    The session joins an outer transaction in SAVEPOINT mode: ``commit()``/``rollback()`` inside a
    test only release or roll back a savepoint, and the outer transaction is rolled back at the
    end, so tests never leave rows behind and never see each other's data.
    """
    engine = create_engine(make_settings(tmp_path), application_name="visioniq-tests")
    try:
        async with engine.connect() as connection:
            outer = await connection.begin()
            session = create_session_factory(engine)(
                bind=connection, join_transaction_mode="create_savepoint"
            )
            try:
                yield session
            finally:
                await session.close()
                await outer.rollback()
    finally:
        await engine.dispose()


# ── Redis fixtures ────────────────────────────────────────────


def assert_is_test_redis(url: str) -> None:
    """Redis database 0 is the development/broker database; tests never use it."""
    path = urlsplit(url).path.strip("/")
    database = int(path) if path else 0
    if database == 0:
        raise RuntimeError(
            "Refusing to run Redis tests against database 0. Set VISIONIQ_TEST_REDIS_URL to a "
            "dedicated database (default: redis://localhost:6379/15)."
        )


@pytest.fixture
def redis_namespace() -> str:
    """A key prefix unique to one test; only keys under it are ever deleted (never FLUSHDB)."""
    return f"viq-test:{uuid.uuid4().hex}"


@pytest.fixture
async def redis_client(redis_namespace: str) -> AsyncIterator[Redis]:
    assert_is_test_redis(TEST_REDIS_URL)
    client = create_redis(make_settings(Path("unused")))  # the application's pool configuration
    try:
        yield client
    finally:
        keys = [key async for key in client.scan_iter(match=f"{redis_namespace}:*", count=500)]
        if keys:
            await client.delete(*keys)
        await client.aclose()


# ── Log capture ───────────────────────────────────────────────

LogReader = Callable[[], list[dict[str, Any]]]


@pytest.fixture(autouse=True)
def isolated_logging() -> Iterator[None]:
    """Undo whatever logging configuration a test installed (security review F12).

    ``create_app()`` and :func:`json_logs` point the root logger at the ``sys.stdout`` of the
    moment. Under ``capsys`` that stream is closed when the test ends, so any later log call (a
    Redis debug line in another test's teardown, say) failed with "--- Logging error ---"; and
    a test's DEBUG level leaked into every test after it. Afterwards, the handlers installed by
    :func:`visioniq.core.logging.configure_logging` are removed and the root level is restored.
    pytest's own capture handlers are left alone.
    """
    level = logging.getLogger().level
    yield
    reset_logging(level)


def reset_logging(level: int) -> None:
    """Remove the handlers installed by ``configure_logging`` and restore the root level."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler.formatter, structlog.stdlib.ProcessorFormatter):
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def read_json_logs(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    """Rendered JSON log lines written since the last read (what operators would see)."""
    lines = capsys.readouterr().out.splitlines()
    return [json.loads(line) for line in lines if line.startswith("{")]


class _CurrentStdout:
    """Writes to whatever ``sys.stdout`` is at emit time: pytest swaps the captured stream
    between fixture setup and the test call."""

    def write(self, text: str) -> int:
        return sys.stdout.write(text)

    def flush(self) -> None:
        sys.stdout.flush()


@pytest.fixture
def json_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Iterator[LogReader]:
    """Configure JSON logging at DEBUG and return a reader for the rendered events.

    Asserting on rendered output (not structlog's capture_logs) also covers redaction and
    exception rendering, and is unaffected by loggers cached by earlier tests. Apps created in
    the test must use ``JSON_LOGGING`` settings, because create_app reconfigures logging.

    Logging is reset when this fixture is torn down, which is before ``capsys`` closes its
    stream: fixtures torn down later (``redis_client`` cleanup, say) must not log into it.
    """
    level = logging.getLogger().level
    configure_logging(make_settings(tmp_path, **JSON_LOGGING))
    handler = logging.getLogger().handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    handler.setStream(cast(TextIO, _CurrentStdout()))
    capsys.readouterr()
    yield lambda: read_json_logs(capsys)
    reset_logging(level)


JSON_LOGGING: dict[str, object] = {"log_format": "json", "log_level": "DEBUG"}


# ── Auth API fixtures (helpers in tests/auth_support.py) ─────


@pytest.fixture
def clean_database(migrated_database_url: str) -> Iterator[None]:
    """Each test gets its own namespace. No database or schema is reset."""
    from sqlalchemy import create_engine as sync_engine

    from visioniq.db.base import Base

    assert_is_test_database(migrated_database_url)
    schema = "isolation_" + uuid.uuid4().hex
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PGOPTIONS", f"-c search_path={schema},public")
        engine = sync_engine(migrated_database_url)
        try:
            with engine.begin() as conn:
                conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
                Base.metadata.create_all(conn, checkfirst=False)
                conn.exec_driver_sql("INSERT INTO ml_models SELECT * FROM public.ml_models")
            yield
        finally:
            engine.dispose()


@pytest.fixture
async def auth_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
) -> "AsyncIterator[AuthApp]":
    """The real app on visioniq_test and Redis DB 15, with cheap Argon2."""
    from tests.auth_support import AuthApp, patch_auth_resources

    hashers = patch_auth_resources(monkeypatch, redis_namespace)
    app = create_app(make_settings(tmp_path, email_backend="memory"))
    async with running_client(app) as http_client:
        for hasher in hashers:
            hasher.started = 0  # count only work done by the test (not the startup dummy hash)
        yield AuthApp(app=app, client=http_client, hashers=hashers)


@pytest.fixture
def world(tmp_path: Path, clean_database: None) -> "Iterator[World]":
    """A workspace with one stored image in visioniq_test, for the analysis job tests (B9)."""
    from tests.analysis_support import create_world

    created = create_world(tmp_path)
    try:
        yield created
    finally:
        created.engine.dispose()


@pytest.fixture
def sessions(clean_database: None) -> "Iterator[sessionmaker[Session]]":
    """Synchronous sessions on the test database, as the notifier uses (tables emptied)."""
    from sqlalchemy import create_engine as create_sync_engine
    from sqlalchemy.orm import sessionmaker

    assert_is_test_database(TEST_DATABASE_URL)
    engine = create_sync_engine(
        TEST_DATABASE_URL,
        pool_size=8,
        hide_parameters=True,
        connect_args={"application_name": "visioniq-tests-notifier"},
    )
    try:
        yield sessionmaker(engine, expire_on_commit=False, autoflush=False)
    finally:
        engine.dispose()
