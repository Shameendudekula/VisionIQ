"""Migration 41b0ad6d7f96 (``media_assets``, B8) and the table's constraints.

Like the other migration tests, these move the test database between revisions and restore
``head`` in a ``finally`` block; they run only against the designated test database. Constraint
tests run inside a transaction that is always rolled back.
"""

import io
import uuid
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool

from tests.conftest import alembic_config, assert_is_test_database
from tests.test_verification_migration import ARGON2ID_HASH, config

pytestmark = pytest.mark.integration

REVISION = "41b0ad6d7f96"
PREVIOUS = "073ba82d3828"
# Later revisions (B9's analysis tables) sit on top of this one, so "head" is HEAD, not REVISION.
SCRIPTS = ScriptDirectory.from_config(alembic_config("postgresql+psycopg:///unused_test"))
_HEAD = SCRIPTS.get_current_head()
assert _HEAD is not None
HEAD: str = _HEAD
SHA = b"\x01" * 32


@pytest.fixture
def engine(migrated_database_url: str) -> Iterator[Engine]:
    assert_is_test_database(migrated_database_url)
    sync_engine = create_engine(migrated_database_url, poolclass=NullPool)
    try:
        yield sync_engine
    finally:
        try:
            with sync_engine.begin() as connection:
                if table_exists(connection):
                    connection.execute(text("DELETE FROM media_assets"))
                connection.execute(text("DELETE FROM workspaces"))
                connection.execute(text("DELETE FROM sessions"))
                connection.execute(text("DELETE FROM users"))
            command.upgrade(alembic_config(migrated_database_url), "head")
        finally:
            sync_engine.dispose()


def table_exists(connection: Connection) -> bool:
    return bool(connection.scalar(text("SELECT to_regclass('media_assets') IS NOT NULL")))


def version(engine: Engine) -> str | None:
    with engine.connect() as connection:
        value = connection.scalar(text("SELECT version_num FROM alembic_version"))
    return str(value) if value is not None else None


def workspace(connection: Connection) -> uuid.UUID:
    user_id, workspace_id = uuid.uuid4(), uuid.uuid4()
    connection.execute(
        text(
            "INSERT INTO users (id, email, password_hash, display_name, email_verified_at) "
            "VALUES (:id, :email, :hash, 'Media', now())"
        ),
        {"id": user_id, "email": f"{user_id}@example.com", "hash": ARGON2ID_HASH},
    )
    connection.execute(
        text("INSERT INTO workspaces (id, owner_id, name) VALUES (:id, :owner, 'Personal')"),
        {"id": workspace_id, "owner": user_id},
    )
    return workspace_id


def insert_media(connection: Connection, workspace_id: uuid.UUID, **overrides: object) -> uuid.UUID:
    media_id = uuid.uuid4()
    values: dict[str, object] = {
        "id": media_id,
        "workspace_id": workspace_id,
        "storage_key": f"workspaces/{workspace_id}/media/{media_id}/original.png",
        "content_type": "image/png",
        "size_bytes": 100,
        "sha256": SHA,
        "width": 10,
        "height": 20,
        "orientation": None,
        "display_name": "photo.png",
    }
    values.update(overrides)
    connection.execute(
        text(
            "INSERT INTO media_assets (id, workspace_id, storage_key, content_type, size_bytes, "
            "sha256, width, height, orientation, display_name) VALUES (:id, :workspace_id, "
            ":storage_key, :content_type, :size_bytes, :sha256, :width, :height, :orientation, "
            ":display_name)"
        ),
        values,
    )
    return media_id


# ── migration ─────────────────────────────────────────────────


def test_this_revision_is_applied_at_head(engine: Engine) -> None:
    assert REVISION in {script.revision for script in SCRIPTS.walk_revisions("base", HEAD)}
    assert version(engine) == HEAD
    with engine.connect() as connection:
        assert table_exists(connection)


def test_empty_table_round_trips_without_options(
    engine: Engine, migrated_database_url: str
) -> None:
    command.downgrade(alembic_config(migrated_database_url), PREVIOUS)
    assert version(engine) == PREVIOUS
    with engine.connect() as connection:
        assert not table_exists(connection)

    command.upgrade(alembic_config(migrated_database_url), "head")
    assert version(engine) == HEAD


def test_downgrade_refuses_while_media_exist(engine: Engine, migrated_database_url: str) -> None:
    with engine.begin() as connection:
        insert_media(connection, workspace(connection))

    with pytest.raises(RuntimeError, match="Refusing to downgrade: media_assets has rows"):
        command.downgrade(alembic_config(migrated_database_url), PREVIOUS)
    assert version(engine) == HEAD  # the refused downgrade changed nothing
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM media_assets")) == 1

    command.downgrade(config(migrated_database_url, allow_data_loss="true"), PREVIOUS)
    assert version(engine) == PREVIOUS


def test_offline_sql_creates_the_table(migrated_database_url: str) -> None:
    cfg = alembic_config(migrated_database_url)
    cfg.output_buffer = io.StringIO()
    command.upgrade(cfg, f"{PREVIOUS}:{REVISION}", sql=True)
    script = cfg.output_buffer.getvalue()

    assert "CREATE TABLE media_assets" in script
    assert "ck_media_assets_storage_key_matches_row" in script


# ── constraints ───────────────────────────────────────────────


@pytest.fixture
def connection(engine: Engine) -> Iterator[Connection]:
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()


def test_a_valid_row_is_accepted(connection: Connection) -> None:
    insert_media(connection, workspace(connection), orientation=6)


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"content_type": "image/gif"}, "ck_media_assets_content_type_allowed"),
        ({"content_type": "image/jpeg"}, "ck_media_assets_storage_key_matches_row"),  # key says png
        ({"size_bytes": 0}, "ck_media_assets_size_positive"),
        ({"width": 0}, "ck_media_assets_dimensions_positive"),
        ({"orientation": 9}, "ck_media_assets_orientation_valid"),
        ({"orientation": 0}, "ck_media_assets_orientation_valid"),
        ({"sha256": b"\x01" * 31}, "ck_media_assets_sha256_length"),
        ({"display_name": " \t "}, "ck_media_assets_display_name_not_blank"),
        ({"storage_key": "workspaces/../../etc/passwd"}, "ck_media_assets_storage_key_matches_row"),
    ],
)
def test_invalid_rows_are_refused(
    connection: Connection, overrides: dict[str, object], constraint: str
) -> None:
    workspace_id = workspace(connection)
    with pytest.raises(IntegrityError, match=constraint), connection.begin_nested():
        insert_media(connection, workspace_id, **overrides)


def test_a_row_cannot_point_at_another_workspaces_object(connection: Connection) -> None:
    mine, theirs = workspace(connection), workspace(connection)
    media_id = uuid.uuid4()
    with pytest.raises(IntegrityError, match="storage_key_matches_row"), connection.begin_nested():
        insert_media(
            connection,
            mine,
            id=media_id,
            storage_key=f"workspaces/{theirs}/media/{media_id}/original.png",
        )


def test_content_is_unique_per_workspace_only(connection: Connection) -> None:
    first, second = workspace(connection), workspace(connection)
    insert_media(connection, first)
    insert_media(connection, second)  # same content in another workspace is fine

    with (
        pytest.raises(IntegrityError, match="uq_media_assets_workspace_id_sha256"),
        connection.begin_nested(),
    ):
        insert_media(connection, first)


def test_a_workspace_with_media_cannot_be_deleted_directly(connection: Connection) -> None:
    workspace_id = workspace(connection)
    insert_media(connection, workspace_id)

    with (
        pytest.raises(IntegrityError, match="fk_media_assets_workspace_id_workspaces"),
        connection.begin_nested(),
    ):
        connection.execute(text("DELETE FROM workspaces WHERE id = :id"), {"id": workspace_id})
