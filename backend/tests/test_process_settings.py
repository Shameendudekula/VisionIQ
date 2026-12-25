"""Production settings are validated per process (security review F1).

Each process is held to the rules for what it actually uses; the API keeps its full set, and the
notifier never needs (and refuses) the application's master secret. Settings are loaded from
environment variables only, as in a deployment, from a directory without a ``.env`` file.
"""

import io
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from pydantic import SecretStr, ValidationError

from tests.conftest import (
    TEST_DATABASE_URL,
    TEST_SECRET_KEY,
    alembic_config,
    build_settings,
    make_notifier_settings,
    make_settings,
)
from visioniq.core import config
from visioniq.core.config import (
    MigrationSettings,
    NotifierSettings,
    ProcessRole,
    Settings,
    WorkerSettings,
)
from visioniq.main import create_app
from visioniq.modules.notifications.health import HeartbeatWriter
from visioniq.worker import outbox_dispatcher
from visioniq.worker.app import create_celery_app

API_ENV = {
    "VISIONIQ_ENVIRONMENT": "production",
    "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
    "VISIONIQ_SECRET_KEY": TEST_SECRET_KEY,
    "VISIONIQ_TRUSTED_PROXIES": "10.0.0.10",
    "VISIONIQ_CORS_ORIGINS": "https://app.example.com",
}
NOTIFIER_ENV = {
    "VISIONIQ_ENVIRONMENT": "production",
    "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
    "VISIONIQ_PUBLIC_APP_URL": "https://app.example.com",
    "VISIONIQ_EMAIL_BACKEND": "smtp",
    "VISIONIQ_SMTP_HOST": "smtp.example.com",
    "VISIONIQ_EMAIL_FROM": "VisionIQ <no-reply@notify.visioniq-selfhosted.net>",
}
WORKER_ENV = {
    "VISIONIQ_ENVIRONMENT": "production",
    "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
    "VISIONIQ_REDIS_URL": "redis://redis:6379/0",
}
MIGRATION_ENV = {"VISIONIQ_ENVIRONMENT": "production", "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL}

_CACHED = (
    config.get_settings,
    config.get_worker_settings,
    config.get_notifier_settings,
    config.get_migration_settings,
)


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[pytest.MonkeyPatch]:
    """No VISIONIQ_* variables, no .env file and no cached settings: only what a test sets."""
    for key in list(os.environ):
        if key.startswith("VISIONIQ_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    for cached in _CACHED:
        cached.cache_clear()
    yield monkeypatch
    for cached in _CACHED:
        cached.cache_clear()


def use(env: pytest.MonkeyPatch, values: dict[str, str], **changes: str | None) -> None:
    for key, value in {**values, **changes}.items():
        if value is None:
            env.delenv(key, raising=False)
        else:
            env.setenv(key, value)


# ── Minimal valid production configuration per process ────────


def test_api_minimal_production_configuration(environment: pytest.MonkeyPatch) -> None:
    use(environment, API_ENV)
    settings = Settings(_env_file=None)
    assert settings.process_role is ProcessRole.API
    # Email settings are not needed: the API never sends email.
    assert settings.email_backend == "file"
    assert settings.smtp_host == ""


def test_notifier_minimal_production_configuration(environment: pytest.MonkeyPatch) -> None:
    use(environment, NOTIFIER_ENV)
    settings = NotifierSettings(_env_file=None)
    assert settings.process_role is ProcessRole.NOTIFIER
    # No secret key, trusted proxies or https CORS origins are required.
    assert settings.secret_key is None
    assert settings.trusted_proxies == []
    assert settings.cors_origins == ["http://localhost:3000"]


def test_worker_minimal_production_configuration(environment: pytest.MonkeyPatch) -> None:
    use(environment, WORKER_ENV)
    settings = WorkerSettings(_env_file=None)
    assert settings.process_role is ProcessRole.WORKER
    assert settings.secret_key is None
    assert settings.smtp_host == ""


def test_migration_minimal_production_configuration(environment: pytest.MonkeyPatch) -> None:
    use(environment, MIGRATION_ENV)
    settings = MigrationSettings(_env_file=None)
    assert settings.process_role is ProcessRole.MIGRATIONS
    assert str(settings.database_url) == TEST_DATABASE_URL


# ── Missing or unsafe required settings fail with clear errors ─


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"VISIONIQ_SECRET_KEY": None}, "VISIONIQ_SECRET_KEY is required in production"),
        ({"VISIONIQ_TRUSTED_PROXIES": None}, "VISIONIQ_TRUSTED_PROXIES is required"),
        ({"VISIONIQ_TRUSTED_PROXIES": "10.0.0.0/24"}, "exact proxy addresses"),
        ({"VISIONIQ_CORS_ORIGINS": "http://app.example.com"}, "only https:// origins"),
        ({"VISIONIQ_SESSION_COOKIE_SECURE": "false"}, "SESSION_COOKIE_SECURE must not be false"),
        ({"VISIONIQ_DATABASE_ECHO": "true"}, "VISIONIQ_DATABASE_ECHO must be false"),
    ],
)
def test_api_production_rules_still_apply(
    environment: pytest.MonkeyPatch, change: dict[str, str | None], message: str
) -> None:
    use(environment, API_ENV, **change)
    with pytest.raises(ValidationError, match=message) as info:
        Settings(_env_file=None)
    assert "api process" in str(info.value)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"VISIONIQ_PUBLIC_APP_URL": "http://app.example.com"}, "PUBLIC_APP_URL must be an https"),
        ({"VISIONIQ_EMAIL_BACKEND": "file"}, "VISIONIQ_EMAIL_BACKEND must be smtp"),
        ({"VISIONIQ_SMTP_HOST": None}, "VISIONIQ_SMTP_HOST is required"),
        ({"VISIONIQ_SMTP_SECURITY": "none"}, "VISIONIQ_SMTP_SECURITY must be starttls or ssl"),
        ({"VISIONIQ_EMAIL_FROM": "not an address"}, "VISIONIQ_EMAIL_FROM must contain a valid"),
        # Security review F11: the placeholder default, or any reserved domain, is refused.
        ({"VISIONIQ_EMAIL_FROM": None}, "VISIONIQ_EMAIL_FROM must be an address on your own"),
        (
            {"VISIONIQ_EMAIL_FROM": "VisionIQ <no-reply@visioniq.example.com>"},
            "VISIONIQ_EMAIL_FROM must be an address on your own",
        ),
        ({"VISIONIQ_DATABASE_ECHO": "true"}, "VISIONIQ_DATABASE_ECHO must be false"),
    ],
)
def test_notifier_production_rules(
    environment: pytest.MonkeyPatch, change: dict[str, str | None], message: str
) -> None:
    use(environment, NOTIFIER_ENV, **change)
    with pytest.raises(ValidationError, match=message) as info:
        NotifierSettings(_env_file=None)
    assert "notifier process" in str(info.value)


def test_the_notifier_refuses_the_master_secret_in_production(
    environment: pytest.MonkeyPatch,
) -> None:
    use(environment, NOTIFIER_ENV, VISIONIQ_SECRET_KEY=TEST_SECRET_KEY)
    with pytest.raises(ValidationError, match="must not be given to the notifier") as info:
        NotifierSettings(_env_file=None)
    assert TEST_SECRET_KEY not in str(info.value)


def test_a_blank_secret_is_not_a_secret_for_the_notifier(environment: pytest.MonkeyPatch) -> None:
    # Compose passes ${VISIONIQ_SECRET_KEY:-} as an empty string; it counts as unset.
    use(environment, NOTIFIER_ENV, VISIONIQ_SECRET_KEY="")
    assert NotifierSettings(_env_file=None).secret_key is None


def test_the_worker_still_refuses_sql_echo(environment: pytest.MonkeyPatch) -> None:
    use(environment, WORKER_ENV, VISIONIQ_DATABASE_ECHO="true")
    with pytest.raises(ValidationError, match="worker process: VISIONIQ_DATABASE_ECHO"):
        WorkerSettings(_env_file=None)


def test_consistency_rules_apply_to_every_process(environment: pytest.MonkeyPatch) -> None:
    use(
        environment,
        {"VISIONIQ_DATABASE_URL": TEST_DATABASE_URL, "VISIONIQ_SECRET_KEY": "too-short"},
    )
    for settings_class in (Settings, WorkerSettings, NotifierSettings, MigrationSettings):
        with pytest.raises(ValidationError, match="at least 32 characters"):
            settings_class(_env_file=None)


# ── Unused settings never become mandatory ────────────────────


def test_no_process_requires_settings_it_does_not_use(environment: pytest.MonkeyPatch) -> None:
    use(
        environment,
        {"VISIONIQ_ENVIRONMENT": "production", "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL},
    )
    # Only the environment and the database URL (every process needs it; it has no default):
    # valid for migrations and the worker, invalid only where needed.
    MigrationSettings(_env_file=None)
    WorkerSettings(_env_file=None)
    with pytest.raises(ValidationError) as notifier:
        NotifierSettings(_env_file=None)
    assert "VISIONIQ_SECRET_KEY" not in str(notifier.value)
    assert "VISIONIQ_TRUSTED_PROXIES" not in str(notifier.value)
    assert "VISIONIQ_CORS_ORIGINS" not in str(notifier.value)
    with pytest.raises(ValidationError) as api:
        Settings(_env_file=None)
    assert "SMTP" not in str(api.value)
    assert "PUBLIC_APP_URL" not in str(api.value)


# ── The API's rules cannot be bypassed ────────────────────────


def test_the_role_cannot_be_chosen_from_the_environment(environment: pytest.MonkeyPatch) -> None:
    use(environment, NOTIFIER_ENV, VISIONIQ_PROCESS_ROLE="notifier")
    with pytest.raises(ValidationError, match=r"api process: .*VISIONIQ_SECRET_KEY is required"):
        Settings(_env_file=None)


def test_the_notifiers_configuration_is_not_enough_for_the_api(
    environment: pytest.MonkeyPatch,
) -> None:
    use(environment, NOTIFIER_ENV)
    with pytest.raises(ValidationError) as info:
        Settings(_env_file=None)
    for variable in ("VISIONIQ_SECRET_KEY", "VISIONIQ_TRUSTED_PROXIES", "VISIONIQ_CORS_ORIGINS"):
        assert variable in str(info.value)


@pytest.mark.parametrize("settings_class", [WorkerSettings, NotifierSettings, MigrationSettings])
def test_the_api_refuses_another_process_settings(
    tmp_path: Path, settings_class: type[Settings]
) -> None:
    settings = build_settings(settings_class, tmp_path, secret_key=None)
    with pytest.raises(TypeError, match="needs the API's Settings"):
        create_app(settings)


@pytest.mark.parametrize("settings_class", [Settings, WorkerSettings, MigrationSettings])
def test_the_notifier_refuses_another_process_settings(
    tmp_path: Path, settings_class: type[Settings]
) -> None:
    settings = build_settings(settings_class, tmp_path, email_backend="file")
    with pytest.raises(TypeError, match="needs NotifierSettings"):
        outbox_dispatcher.build_dispatcher(settings)  # type: ignore[arg-type]


# ── Each entry point loads its own process settings ───────────


def test_the_celery_worker_starts_with_worker_settings_only(
    environment: pytest.MonkeyPatch,
) -> None:
    use(environment, WORKER_ENV)
    app = create_celery_app()
    assert app.conf.broker_url == "redis://redis:6379/0"


def test_migrations_run_with_the_database_url_only(environment: pytest.MonkeyPatch) -> None:
    use(environment, MIGRATION_ENV)
    cfg = alembic_config(TEST_DATABASE_URL)
    del cfg.attributes["database_url"]  # make env.py load MigrationSettings itself
    cfg.output_buffer = io.StringIO()
    command.upgrade(cfg, "head", sql=True)  # offline: renders SQL, connects to nothing
    assert "CREATE TABLE users" in cfg.output_buffer.getvalue()


@pytest.mark.integration
def test_the_notifier_starts_without_the_master_secret(
    environment: pytest.MonkeyPatch, migrated_database_url: str, tmp_path: Path
) -> None:
    """Production notifier settings load without VISIONIQ_SECRET_KEY, and its health check runs.
    Since F14 the check also needs a live heartbeat, so one is recorded first."""
    heartbeat_file = tmp_path / "heartbeat.json"
    writer = HeartbeatWriter(heartbeat_file)
    writer.start()
    writer.success()
    use(environment, NOTIFIER_ENV, VISIONIQ_NOTIFIER_HEARTBEAT_FILE=str(heartbeat_file))
    assert outbox_dispatcher.main(["--check"]) == 0


def test_the_notifier_process_refuses_a_secret_in_production(
    environment: pytest.MonkeyPatch,
) -> None:
    use(environment, NOTIFIER_ENV, VISIONIQ_SECRET_KEY=TEST_SECRET_KEY)
    # The entry point exits with a one-line, value-free message (Step 0).
    with pytest.raises(SystemExit, match="must not be given to the notifier") as info:
        outbox_dispatcher.main(["--check"])
    assert TEST_SECRET_KEY not in str(info.value)


def test_the_notifier_drops_a_development_secret(tmp_path: Path) -> None:
    settings = make_notifier_settings(tmp_path, secret_key=SecretStr(TEST_SECRET_KEY))
    assert settings.secret_key is not None
    cleaned = outbox_dispatcher.without_master_secret(settings)
    assert cleaned.secret_key is None
    assert isinstance(cleaned, NotifierSettings)
    assert outbox_dispatcher.without_master_secret(cleaned) is cleaned


def test_test_settings_helpers_match_their_process(tmp_path: Path) -> None:
    assert make_settings(tmp_path).process_role is ProcessRole.API
    assert make_notifier_settings(tmp_path).process_role is ProcessRole.NOTIFIER
    assert make_notifier_settings(tmp_path).secret_key is None
