"""Explicit database configuration, and configuration errors that never leak values (Step 0).

- The settings once defaulted to ``visioniq_dev``: a process started without configuration
  connected to the developer's own database. The URL is now required in every process, and
  each entry point refuses to start with one clear, value-free line.
- Pydantic quotes rejected input in its errors: a malformed URL's password, or, for a missing
  field, every other value it was given (Step 0 probe, 2026-11-23). ``hide_input_in_errors``
  alone does not cover every path, so each one is checked here with planted fake credentials:
  validation errors, the loaders' :class:`ConfigurationError`, ``repr()``, the entry points'
  output, log lines (console and JSON, including rendered exceptions) and the readiness check.

Every value planted below is fake and exists only in this file.
"""

import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import NullPool

from tests.conftest import (
    BACKEND_ROOT,
    JSON_LOGGING,
    TEST_DATABASE_URL,
    make_settings,
    running_client,
)
from visioniq.core import config
from visioniq.core.config import (
    ConfigurationError,
    MigrationSettings,
    NotifierSettings,
    Settings,
    WorkerSettings,
    load_settings,
)
from visioniq.core.logging import configure_logging, get_logger
from visioniq.main import create_app

FAKE_DATABASE_PASSWORD = "QzDbPwStepZeroNotReal"
FAKE_REDIS_PASSWORD = "QzRedisPwStepZeroNotReal"
FAKE_SMTP_PASSWORD = "QzSmtpPwStepZeroNotReal"
# Long and varied enough to pass the secret-key rules, so it is configured, not rejected.
FAKE_SECRET_KEY = "QzMastrKyStepZero-NotReal-ForTestsOnly"
PLANTED = (FAKE_DATABASE_PASSWORD, FAKE_REDIS_PASSWORD, FAKE_SMTP_PASSWORD, FAKE_SECRET_KEY)

PLANTED_ENV = {
    "VISIONIQ_SECRET_KEY": FAKE_SECRET_KEY,
    "VISIONIQ_SMTP_USERNAME": "fake-user",
    "VISIONIQ_SMTP_PASSWORD": FAKE_SMTP_PASSWORD,
    "VISIONIQ_SMTP_SECURITY": "starttls",
    "VISIONIQ_REDIS_URL": f"redis://:{FAKE_REDIS_PASSWORD}@redis.invalid:6379/0",
}
SETTINGS_CLASSES = [Settings, WorkerSettings, NotifierSettings, MigrationSettings]
MALFORMED_DATABASE_URLS = [
    f"mysql://visioniq:{FAKE_DATABASE_PASSWORD}@db.invalid:3306/visioniq",
    f"postgresql+psycopg://visioniq:{FAKE_DATABASE_PASSWORD}@db.invalid:notaport/visioniq",
    f"visioniq:{FAKE_DATABASE_PASSWORD}@db.invalid/visioniq",
    f"postgresql+psycopg://visioniq:{FAKE_DATABASE_PASSWORD}@db.invalid:99999/visioniq",
]
_LOADERS = (
    config.get_settings,
    config.get_worker_settings,
    config.get_notifier_settings,
    config.get_migration_settings,
)


FRAGMENT = 6  # pydantic truncates long inputs in its messages: a leak can be partial


def assert_no_planted_values(output: str) -> None:
    """No planted value, and no piece of one, appears in ``output``."""
    leaked = [
        value
        for value in PLANTED
        if any(value[i : i + FRAGMENT] in output for i in range(len(value) - FRAGMENT + 1))
    ]
    assert leaked == [], "configured secret values (or parts of them) appeared in the output"


def test_the_leak_check_catches_partial_leaks() -> None:
    with pytest.raises(AssertionError):
        assert_no_planted_values(f"input_value='mysql://u:{FAKE_DATABASE_PASSWORD[:9]}...'")


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[pytest.MonkeyPatch]:
    """No VISIONIQ_* variables except the planted fake credentials, no .env file (the working
    directory is empty) and no cached settings."""
    for key in list(os.environ):
        if key.startswith("VISIONIQ_"):
            monkeypatch.delenv(key)
    for key, value in PLANTED_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    for loader in _LOADERS:
        loader.cache_clear()
    yield monkeypatch
    for loader in _LOADERS:
        loader.cache_clear()


# ── No default database ──────────────────────────────────────


@pytest.mark.parametrize("settings_class", SETTINGS_CLASSES)
def test_every_process_requires_the_database_url(settings_class: type[Settings]) -> None:
    assert settings_class.model_fields["database_url"].is_required()


@pytest.mark.parametrize("settings_class", SETTINGS_CLASSES)
def test_validation_errors_hide_their_input(settings_class: type[Settings]) -> None:
    assert settings_class.model_config.get("hide_input_in_errors") is True


@pytest.mark.parametrize("settings_class", SETTINGS_CLASSES)
def test_settings_from_the_environment_use_the_test_database(
    settings_class: type[Settings],
) -> None:
    """conftest sets the test database before any test module imports the worker app, so no
    settings loaded during a test run take a developer's database URL from backend/.env."""
    assert os.environ["VISIONIQ_DATABASE_URL"] == TEST_DATABASE_URL
    assert str(settings_class(_env_file=None).database_url) == TEST_DATABASE_URL


def test_no_code_names_the_development_database() -> None:
    sources = [*(BACKEND_ROOT / "src").rglob("*.py"), *(BACKEND_ROOT / "migrations").rglob("*.py")]
    assert sources
    offending = [str(p) for p in sources if "visioniq_dev" in p.read_text(encoding="utf-8")]
    assert offending == []


@pytest.mark.parametrize("settings_class", SETTINGS_CLASSES)
def test_a_missing_database_url_is_refused_without_quoting_other_values(
    environment: pytest.MonkeyPatch, settings_class: type[Settings]
) -> None:
    with pytest.raises(ValidationError) as info:
        settings_class(_env_file=None)

    errors = info.value.errors(include_input=False)
    assert [(e["loc"], e["type"]) for e in errors] == [(("database_url",), "missing")]
    assert_no_planted_values(str(info.value))
    assert_no_planted_values(repr(info.value))


@pytest.mark.parametrize("url", MALFORMED_DATABASE_URLS)
@pytest.mark.parametrize("settings_class", [Settings, MigrationSettings])
def test_a_malformed_database_url_is_refused_without_quoting_its_password(
    environment: pytest.MonkeyPatch, settings_class: type[Settings], url: str
) -> None:
    environment.setenv("VISIONIQ_DATABASE_URL", url)
    with pytest.raises(ValidationError) as info:
        settings_class(_env_file=None)

    assert [e["loc"][0] for e in info.value.errors(include_input=False)] == ["database_url"]
    assert_no_planted_values(str(info.value))
    assert_no_planted_values(repr(info.value))


def test_a_malformed_redis_url_is_refused_without_quoting_its_password(
    environment: pytest.MonkeyPatch,
) -> None:
    environment.setenv("VISIONIQ_DATABASE_URL", TEST_DATABASE_URL)
    environment.setenv("VISIONIQ_REDIS_URL", f"http://:{FAKE_REDIS_PASSWORD}@redis.invalid:6379/0")
    with pytest.raises(ValidationError) as info:
        Settings(_env_file=None)

    assert [e["loc"][0] for e in info.value.errors(include_input=False)] == ["redis_url"]
    assert_no_planted_values(str(info.value))


# ── The loaders' ConfigurationError ──────────────────────────


@pytest.mark.parametrize("settings_class", SETTINGS_CLASSES)
def test_the_loader_names_the_missing_variable_and_nothing_else(
    environment: pytest.MonkeyPatch, settings_class: type[Settings]
) -> None:
    with pytest.raises(ConfigurationError) as info:
        load_settings(settings_class)

    message = str(info.value)
    assert message == (
        f"invalid configuration for the {settings_class.process_role.value} process: "
        "VISIONIQ_DATABASE_URL is required: set it in the environment or backend/.env "
        "(see backend/.env.example)"
    )
    # Raised `from None`: a traceback never shows the original ValidationError.
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True


@pytest.mark.parametrize("url", MALFORMED_DATABASE_URLS)
def test_the_loader_reports_a_malformed_url_without_its_password(
    environment: pytest.MonkeyPatch, url: str
) -> None:
    environment.setenv("VISIONIQ_DATABASE_URL", url)
    with pytest.raises(ConfigurationError, match="VISIONIQ_DATABASE_URL: ") as info:
        config.get_migration_settings()

    assert_no_planted_values(str(info.value))
    assert "db.invalid" not in str(info.value)


def test_the_loader_lists_every_field_problem_without_values(
    environment: pytest.MonkeyPatch,
) -> None:
    environment.setenv("VISIONIQ_DATABASE_POOL_SIZE", "a-hundred")
    with pytest.raises(ConfigurationError) as info:
        config.get_settings()

    message = str(info.value)
    assert message.startswith("invalid configuration for the api process: ")
    assert "VISIONIQ_DATABASE_URL is required" in message
    assert "VISIONIQ_DATABASE_POOL_SIZE: Input should be a valid integer" in message
    assert "a-hundred" not in message
    assert_no_planted_values(message)


def test_the_loader_reports_a_broken_rule_without_values(environment: pytest.MonkeyPatch) -> None:
    # A rule across fields (no single location): SMTP credentials without TLS.
    environment.setenv("VISIONIQ_DATABASE_URL", TEST_DATABASE_URL)
    environment.setenv("VISIONIQ_SMTP_SECURITY", "none")
    with pytest.raises(ConfigurationError) as info:
        config.get_notifier_settings()

    message = str(info.value)
    assert message.startswith(
        "invalid configuration for the notifier process: VISIONIQ_SMTP_USERNAME and "
        "VISIONIQ_SMTP_PASSWORD are only sent over TLS"
    )
    assert_no_planted_values(message)


def test_settings_repr_hides_urls_and_secrets(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path,
        database_url=f"postgresql+psycopg://visioniq:{FAKE_DATABASE_PASSWORD}@db.invalid/x_test",
        redis_url=f"redis://:{FAKE_REDIS_PASSWORD}@redis.invalid:6379/0",
        broker_url=f"redis://:{FAKE_REDIS_PASSWORD}@redis.invalid:6379/1",
        smtp_password=FAKE_SMTP_PASSWORD,
        secret_key=FAKE_SECRET_KEY,
    )
    assert_no_planted_values(repr(settings))
    assert_no_planted_values(str(settings))
    assert "database_url" not in repr(settings)


# ── Entry points: one clear line, exit status 1, no values ───


# The alembic command line exits with 255 after printing "FAILED: <message>".
EXIT_STATUS = {"api": 1, "notifier": 1, "migrations": 255}
LOADERS: dict[str, Callable[[], Settings]] = {
    "api": config.get_settings,
    "notifier": config.get_notifier_settings,
    "migrations": config.get_migration_settings,
}
ENTRY_POINTS = {
    "api": ["-m", "visioniq.server"],
    "notifier": ["-m", "visioniq.worker.outbox_dispatcher", "--check"],
    # Offline (--sql): even a configured URL would not be connected to.
    "migrations": [
        "-m",
        "alembic",
        "-c",
        str(BACKEND_ROOT / "alembic.ini"),
        "upgrade",
        "head",
        "--sql",
    ],
}


def run_without_database_url(
    arguments: list[str], cwd: Path, loader: Callable[[], Settings]
) -> subprocess.CompletedProcess[str]:
    """Run an entry point with the planted values and no database URL.

    The process is started only after ``loader`` (the one it uses) has refused the same
    environment in this process. Should a default database ever return, the test then fails
    here instead of starting a process that would connect to it. (On 2026-11-23 a mutation
    run that restored the old default reached ``visioniq_dev`` through the notifier check.)"""
    env = {key: value for key, value in os.environ.items() if not key.startswith("VISIONIQ_")}
    env.update(PLANTED_ENV)
    with pytest.MonkeyPatch.context() as patch:
        for key in [k for k in os.environ if k.startswith("VISIONIQ_")]:
            patch.delenv(key)
        for key, value in PLANTED_ENV.items():
            patch.setenv(key, value)
        patch.chdir(cwd)
        loader.cache_clear()  # type: ignore[attr-defined]
        try:
            loader()
        except ConfigurationError as exc:
            # Refused for the missing URL itself, not for some other problem that could hide
            # a default.
            if "VISIONIQ_DATABASE_URL is required" not in str(exc):
                pytest.fail("refused, but not for the missing database URL: not starting it")
        else:
            pytest.fail("the settings loaded without a database URL: not starting the process")
        finally:
            loader.cache_clear()  # type: ignore[attr-defined]
    return subprocess.run(  # noqa: S603 - fixed arguments, this interpreter
        [sys.executable, *arguments],
        cwd=cwd,  # an empty directory: no .env file is read
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_entry_points_refuse_to_start_without_a_database_url(tmp_path: Path, name: str) -> None:
    result = run_without_database_url(ENTRY_POINTS[name], tmp_path, LOADERS[name])
    output = result.stdout + result.stderr

    assert result.returncode == EXIT_STATUS[name], output
    assert "VISIONIQ_DATABASE_URL is required" in output
    assert "Traceback" not in output
    assert_no_planted_values(output)


def test_the_celery_worker_refuses_to_load_without_a_database_url(tmp_path: Path) -> None:
    # `report` loads the app and connects to nothing. Celery prints its own traceback for an
    # app that fails to load; it must still name the variable and hold no value.
    result = run_without_database_url(
        ["-m", "celery", "-A", "visioniq.worker.app:celery_app", "report"],
        tmp_path,
        config.get_worker_settings,
    )
    output = result.stdout + result.stderr

    assert result.returncode != 0, output
    assert "VISIONIQ_DATABASE_URL is required" in output
    assert_no_planted_values(output)


# ── Logs: console and JSON, including rendered exceptions ────


@pytest.mark.parametrize("log_format", ["console", "json"])
def test_logged_exceptions_never_show_url_passwords(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], log_format: str
) -> None:
    configure_logging(make_settings(tmp_path, log_format=log_format, log_level="INFO"))
    logger = get_logger("visioniq.test")
    url = f"postgresql+psycopg://visioniq:{FAKE_DATABASE_PASSWORD}@db.invalid:5432/visioniq"

    logger.info("connecting", target=url, broker=f"redis://:{FAKE_REDIS_PASSWORD}@r.invalid/0")
    try:
        raise RuntimeError(f"cannot reach {url}")
    except RuntimeError:
        logger.exception("connection_failed")

    output = capsys.readouterr().out
    assert "connection_failed" in output
    # The exception message itself is kept, with the password masked.
    assert "cannot reach postgresql+psycopg://visioniq:***@db.invalid" in output
    assert_no_planted_values(output)


@pytest.mark.parametrize("log_format", ["console", "json"])
def test_a_logged_configuration_error_holds_no_values(
    environment: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    log_format: str,
) -> None:
    configure_logging(make_settings(tmp_path, log_format=log_format, log_level="INFO"))
    environment.setenv("VISIONIQ_DATABASE_URL", MALFORMED_DATABASE_URLS[0])
    try:
        config.get_settings()
    except ConfigurationError:
        get_logger("visioniq.test").exception("startup_failed")

    output = capsys.readouterr().out
    assert "VISIONIQ_DATABASE_URL" in output
    assert_no_planted_values(output)


def test_a_failed_database_connection_never_shows_the_password(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The driver's and SQLAlchemy's error text, and its log line, against a closed port."""
    configure_logging(make_settings(tmp_path, log_format="json", log_level="INFO"))
    url = f"postgresql+psycopg://visioniq:{FAKE_DATABASE_PASSWORD}@127.0.0.1:1/visioniq_test"
    engine = create_engine(url, poolclass=NullPool, connect_args={"connect_timeout": 1})
    try:
        with pytest.raises(OperationalError) as info, engine.connect() as connection:
            connection.execute(text("select 1"))
        assert_no_planted_values(str(info.value))
        assert_no_planted_values(repr(engine))
        get_logger("visioniq.test").error("database_unreachable", exc_info=info.value)
    finally:
        engine.dispose()

    assert_no_planted_values(capsys.readouterr().out)


@pytest.mark.integration
async def test_readiness_never_shows_the_database_password(
    media_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_settings(
        media_root,
        **JSON_LOGGING,
        database_url=f"postgresql+psycopg://visioniq:{FAKE_DATABASE_PASSWORD}@127.0.0.1:1/x_test",
        database_connect_timeout_s=1,
    )
    async with running_client(create_app(settings)) as client:
        response = await client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["checks"]["database"]["status"] == "error"
    assert_no_planted_values(response.text)
    assert_no_planted_values(capsys.readouterr().out)
