"""Migration 073ba82d3828 (email verification and outbox): refusal and downgrade policies.

These tests move the test database between revisions, so each one restores ``head`` and removes
its rows in a ``finally`` block. They run only against the designated test database. Later
revisions (B8's ``media_assets``) sit on top of this one, so "head" is :data:`HEAD`, not
:data:`REVISION`.
"""

import argparse
import io
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.pool import NullPool

from tests.conftest import alembic_config, assert_is_test_database

pytestmark = pytest.mark.integration

PHASE_2_1 = "ee087b126d95"
REVISION = "073ba82d3828"
SCRIPTS = ScriptDirectory.from_config(alembic_config("postgresql+psycopg:///unused_test"))
_HEAD = SCRIPTS.get_current_head()
assert _HEAD is not None
HEAD: str = _HEAD
NEW_TABLES = ("pending_registrations", "email_verification_tokens", "email_outbox")
ARGON2ID_HASH = "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHRzYWx0$c29tZWhhc2hlZHZhbHVlZm9ydGVzdHM"
MARKER_EMAIL = "migration-test@example.com"


def config(url: str, **x_arguments: str) -> Config:
    cfg = alembic_config(url)
    cfg.cmd_opts = argparse.Namespace(x=[f"{key}={value}" for key, value in x_arguments.items()])
    return cfg


@pytest.fixture
def engine(migrated_database_url: str) -> Iterator[Engine]:
    assert_is_test_database(migrated_database_url)
    sync_engine = create_engine(migrated_database_url, poolclass=NullPool)
    try:
        yield sync_engine
    finally:
        try:
            with sync_engine.begin() as connection:
                version = connection.scalar(text("SELECT version_num FROM alembic_version"))
                if version != PHASE_2_1:  # this revision's tables exist
                    connection.execute(text("DELETE FROM email_outbox"))
                    connection.execute(text("DELETE FROM pending_registrations"))
                connection.execute(text("DELETE FROM workspaces"))
                connection.execute(text("DELETE FROM sessions"))
                connection.execute(text("DELETE FROM users"))
            command.upgrade(alembic_config(migrated_database_url), "head")
        finally:
            sync_engine.dispose()


def version(engine: Engine) -> str | None:
    with engine.connect() as connection:
        value = connection.scalar(text("SELECT version_num FROM alembic_version"))
    return str(value) if value is not None else None


def schema_state(engine: Engine) -> dict[str, bool]:
    with engine.connect() as connection:
        state = {
            table: bool(connection.scalar(text("SELECT to_regclass(:t) IS NOT NULL"), {"t": table}))
            for table in NEW_TABLES
        }
        state["users.email_verified_at"] = bool(
            connection.scalar(
                text(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.columns WHERE "
                    "table_schema = 'public' AND table_name = 'users' "
                    "AND column_name = 'email_verified_at')"
                )
            )
        )
    return state


def insert_user(engine: Engine, *, verified: bool | None = None) -> None:
    columns = "email, password_hash, display_name, id"
    values = ":email, :hash, 'Migration', gen_random_uuid()"
    if verified is not None:
        columns += ", email_verified_at"
        values += ", now()" if verified else ", NULL"
    with engine.begin() as connection:
        connection.execute(
            text(f"INSERT INTO users ({columns}) VALUES ({values})"),  # noqa: S608 - fixed text
            {"email": MARKER_EMAIL, "hash": ARGON2ID_HASH},
        )


def test_this_revision_is_applied_at_head(engine: Engine) -> None:
    assert REVISION in {script.revision for script in SCRIPTS.walk_revisions("base", HEAD)}
    assert version(engine) == HEAD
    assert all(schema_state(engine).values())


def test_empty_database_round_trips_without_options(
    engine: Engine, migrated_database_url: str
) -> None:
    command.downgrade(alembic_config(migrated_database_url), PHASE_2_1)
    assert version(engine) == PHASE_2_1
    assert not any(schema_state(engine).values())
    command.upgrade(alembic_config(migrated_database_url), "head")
    assert version(engine) == HEAD
    assert all(schema_state(engine).values())


def test_upgrade_refuses_while_users_exist_and_changes_nothing(
    engine: Engine, migrated_database_url: str
) -> None:
    command.downgrade(alembic_config(migrated_database_url), PHASE_2_1)
    insert_user(engine)

    with pytest.raises(DBAPIError, match="Refusing to upgrade: the users table contains rows"):
        command.upgrade(alembic_config(migrated_database_url), "head")

    # Transactional DDL: nothing from the refused revision exists, the version is unchanged.
    assert version(engine) == PHASE_2_1
    assert not any(schema_state(engine).values())

    # There is no override: even an explicit data-loss opt-in does not bypass the refusal.
    with pytest.raises(DBAPIError, match="Refusing to upgrade"):
        command.upgrade(config(migrated_database_url, allow_data_loss="true"), "head")
    assert version(engine) == PHASE_2_1

    # Once the database is empty again, the upgrade succeeds.
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM users WHERE email = :e"), {"e": MARKER_EMAIL})
    command.upgrade(alembic_config(migrated_database_url), "head")
    assert version(engine) == HEAD


def test_downgrade_refuses_while_registrations_exist(
    engine: Engine, migrated_database_url: str
) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO pending_registrations (id, email, expires_at) "
                "VALUES (gen_random_uuid(), :e, now() + interval '7 days')"
            ),
            {"e": MARKER_EMAIL},
        )

    before = version(engine)
    with pytest.raises(RuntimeError, match="Refusing to downgrade"):
        command.downgrade(alembic_config(migrated_database_url), PHASE_2_1)
    assert version(engine) == before == HEAD
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM pending_registrations")) == 1

    command.downgrade(config(migrated_database_url, allow_data_loss="true"), PHASE_2_1)
    assert version(engine) == PHASE_2_1
    assert not any(schema_state(engine).values())


def test_downgrade_refuses_while_any_account_is_verified(
    engine: Engine, migrated_database_url: str
) -> None:
    insert_user(engine, verified=True)
    before = version(engine)
    with pytest.raises(RuntimeError, match="Refusing to downgrade"):
        command.downgrade(alembic_config(migrated_database_url), PHASE_2_1)
    assert version(engine) == before == HEAD


def test_offline_sql_contains_the_refusal(migrated_database_url: str) -> None:
    """``alembic upgrade --sql`` scripts carry the same no-override check, in SQL."""
    cfg = alembic_config(migrated_database_url)
    cfg.output_buffer = io.StringIO()  # where offline mode writes the SQL script
    command.upgrade(cfg, f"{PHASE_2_1}:{REVISION}", sql=True)
    script = cfg.output_buffer.getvalue()
    lock = script.index("LOCK TABLE users IN ACCESS EXCLUSIVE MODE")
    refusal = script.index("RAISE EXCEPTION 'Refusing to upgrade")
    alter = script.index("ALTER TABLE users ADD COLUMN email_verified_at")
    assert lock < refusal < alter
