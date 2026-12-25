"""Integration tests: identity schema behaviour in PostgreSQL.

Run against the designated test database only (see ``assert_is_test_database`` in conftest). The
schema comes from the real Alembic migration, and every test's writes are rolled back.
Constraint tests assert the exact SQLSTATE and constraint name, so a test cannot pass because a
*different* constraint happened to fire.
"""

import hashlib
import uuid
from collections.abc import Awaitable
from datetime import UTC, datetime, timedelta
from ipaddress import IPv4Address, IPv6Address, ip_interface

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import func, insert, select, text
from sqlalchemy.exc import IntegrityError, InvalidRequestError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from tests.conftest import alembic_config
from visioniq.db.base import Base
from visioniq.modules.identity.models import User, UserSession, Workspace

pytestmark = pytest.mark.integration

UNIQUE_VIOLATION = "23505"
CHECK_VIOLATION = "23514"
NOT_NULL_VIOLATION = "23502"
FOREIGN_KEY_VIOLATION = "23503"
RESTRICT_VIOLATION = "23001"  # ON DELETE RESTRICT (NO ACTION would report 23503)

# Core tables: INSERTs through these bypass ORM validators such as email normalisation.
USERS = Base.metadata.tables["users"]
SESSIONS = Base.metadata.tables["sessions"]
WORKSPACES = Base.metadata.tables["workspaces"]

# Shape of a real argon2-cffi hash; the value itself is irrelevant to these tests.
ARGON2ID_HASH = "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHRzYWx0$c29tZWhhc2hlZHZhbHVlZm9ydGVzdHM"


def sha256(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def new_user(email: str = "alice@example.com", **overrides: object) -> User:
    values: dict[str, object] = {
        "email": email,
        "password_hash": ARGON2ID_HASH,
        "display_name": "Alice",
    }
    return User(**(values | overrides))


def new_session(
    user: User, label: str = "session-1", ttl: timedelta = timedelta(days=7)
) -> UserSession:
    """A session whose token hash is derived from ``label`` (stands in for a random token)."""
    return UserSession(user=user, token_hash=sha256(label), expires_at=datetime.now(UTC) + ttl)


def user_row(**overrides: object) -> dict[str, object]:
    """Column values for a Core INSERT, which bypasses ORM validators such as email
    normalisation — used to prove the database itself enforces each rule."""
    return {
        "email": "core@example.com",
        "password_hash": ARGON2ID_HASH,
        "display_name": "Core",
    } | overrides


async def expect_violation(
    db: AsyncSession,
    operation: Awaitable[object],
    *,
    sqlstate: str,
    constraint: str | None = None,
    column: str | None = None,
) -> None:
    with pytest.raises(IntegrityError) as excinfo:
        await operation
    error = excinfo.value.orig
    assert isinstance(error, psycopg.Error)
    assert error.sqlstate == sqlstate
    if constraint is not None:
        assert error.diag.constraint_name == constraint
    if column is not None:
        assert error.diag.column_name == column
    await db.rollback()


async def count(
    db: AsyncSession, model: type[UserSession] | type[Workspace], user_id: uuid.UUID
) -> int:
    column = UserSession.user_id if model is UserSession else Workspace.owner_id
    result = await db.scalar(select(func.count()).select_from(model).where(column == user_id))
    return int(result or 0)


# ── Migration ─────────────────────────────────────────────────


def test_database_schema_matches_the_models(migrated_database_url: str) -> None:
    """Equivalent of `alembic check`: raises if models and migrations have drifted."""
    command.check(alembic_config(migrated_database_url))


async def test_database_is_at_the_latest_revision_with_citext(
    db_session: AsyncSession, migrated_database_url: str
) -> None:
    head = ScriptDirectory.from_config(alembic_config(migrated_database_url)).get_current_head()

    assert await db_session.scalar(text("SELECT version_num FROM alembic_version")) == head
    assert await db_session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'citext'")
    )


@pytest.mark.parametrize(
    "table",
    [
        "users",
        "sessions",
        "workspaces",
        "pending_registrations",
        "email_verification_tokens",
        "email_outbox",
    ],
)
async def test_database_constraints_and_indexes_match_the_models(
    db_session: AsyncSession, table: str
) -> None:
    """`alembic check` ignores CHECK constraints entirely, so compare every constraint and index
    name in PostgreSQL with the models. (Constraint *semantics* are covered by the tests below.)"""
    metadata_table = Base.metadata.tables[table]
    expected = {str(c.name) for c in metadata_table.constraints} | {
        str(i.name) for i in metadata_table.indexes
    }

    in_database = set(
        (
            await db_session.scalars(
                text(
                    "SELECT conname FROM pg_constraint WHERE conrelid = to_regclass(:t) "
                    # PostgreSQL 18 catalogues NOT NULL as constraints (contype 'n'); nullability
                    # is already compared by `alembic check`.
                    "AND contype <> 'n' "
                    "UNION SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public' AND tablename = :t"
                ),
                {"t": table},
            )
        ).all()
    )

    assert in_database == expected


# ── Users ─────────────────────────────────────────────────────


async def test_user_gets_uuid7_id_normalised_email_and_server_defaults(
    db_session: AsyncSession,
) -> None:
    user = new_user(email="  Alice@Example.COM ")
    db_session.add(user)
    await db_session.flush()
    await db_session.refresh(user)

    assert user.id.version == 7
    assert user.email == "alice@example.com"
    assert user.is_active is True
    assert user.created_at.tzinfo is not None
    assert abs(datetime.now(UTC) - user.created_at) < timedelta(minutes=1)
    assert user.last_login_at is None
    stored = await db_session.scalar(
        text("SELECT email::text FROM users WHERE id = :id"), {"id": user.id}
    )
    assert stored == "alice@example.com"


async def test_email_uniqueness_is_case_insensitive_in_the_database(
    db_session: AsyncSession,
) -> None:
    db_session.add(new_user("alice@example.com"))
    await db_session.flush()

    # Core insert: no ORM normalisation, so only CITEXT can catch the duplicate.
    await expect_violation(
        db_session,
        db_session.execute(insert(USERS).values(user_row(email="ALICE@Example.COM"))),
        sqlstate=UNIQUE_VIOLATION,
        constraint="uq_users_email",
    )


async def test_orm_rejects_the_same_email_in_different_case(db_session: AsyncSession) -> None:
    db_session.add(new_user("alice@example.com"))
    await db_session.flush()

    db_session.add(new_user("Alice@EXAMPLE.com", display_name="Imposter"))
    await expect_violation(
        db_session, db_session.flush(), sqlstate=UNIQUE_VIOLATION, constraint="uq_users_email"
    )


async def test_email_lookups_are_case_insensitive(db_session: AsyncSession) -> None:
    user = new_user("alice@example.com")
    db_session.add(user)
    await db_session.flush()

    found = await db_session.scalar(select(User).where(User.email == "ALICE@EXAMPLE.COM"))

    assert found is user


@pytest.mark.parametrize(
    "password_hash",
    [
        "hunter2",  # plaintext
        "$2b$12$R9h/cIPz0gi.URNNX3kh2OPST9/PgBkqquzi.Ss7KIUgO2t0jWMUW",  # bcrypt
        "$argon2i$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA",  # argon2i, not argon2id
    ],
)
async def test_only_argon2id_password_hashes_can_be_stored(
    db_session: AsyncSession, password_hash: str
) -> None:
    await expect_violation(
        db_session,
        db_session.execute(insert(USERS).values(user_row(password_hash=password_hash))),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_users_password_hash_argon2id",
    )


@pytest.mark.parametrize("email", ["no-at-sign.example.com", "@example.com", f"{'a' * 250}@x.io"])
async def test_email_format_is_checked(db_session: AsyncSession, email: str) -> None:
    await expect_violation(
        db_session,
        db_session.execute(insert(USERS).values(user_row(email=email))),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_users_email_format",
    )


@pytest.mark.parametrize("column", ["email", "password_hash", "display_name"])
async def test_required_user_columns_cannot_be_null(db_session: AsyncSession, column: str) -> None:
    row = user_row()
    del row[column]

    await expect_violation(
        db_session,
        db_session.execute(insert(USERS).values(row)),
        sqlstate=NOT_NULL_VIOLATION,
        column=column,
    )


@pytest.mark.parametrize("display_name", ["   ", " \t\n "])
async def test_display_name_cannot_be_blank(db_session: AsyncSession, display_name: str) -> None:
    db_session.add(new_user(display_name=display_name))

    await expect_violation(
        db_session,
        db_session.flush(),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_users_display_name_not_blank",
    )


# ── Sessions ──────────────────────────────────────────────────


@pytest.mark.parametrize("address", [IPv4Address("203.0.113.7"), IPv6Address("2001:db8::1")])
async def test_session_round_trip_with_defaults(
    db_session: AsyncSession, address: IPv4Address | IPv6Address
) -> None:
    user = new_user()
    session = new_session(user, label="secret-token")
    session.ip_address = address
    session.user_agent = "Mozilla/5.0 (VisionIQ test)"
    db_session.add(session)
    await db_session.flush()
    await db_session.refresh(session)

    assert session.id.version == 7
    assert session.user_id == user.id
    assert session.token_hash == sha256("secret-token")
    assert len(session.token_hash) == 32
    assert session.created_at <= session.last_seen_at < session.expires_at
    assert session.revoked_at is None
    assert session.ip_address == address
    assert session.user_agent == "Mozilla/5.0 (VisionIQ test)"


async def test_session_token_hash_is_unique(db_session: AsyncSession) -> None:
    user = new_user()
    db_session.add_all([new_session(user, label="same"), new_session(user, label="same")])

    await expect_violation(
        db_session,
        db_session.flush(),
        sqlstate=UNIQUE_VIOLATION,
        constraint="uq_sessions_token_hash",
    )


@pytest.mark.parametrize("token_hash", [b"", b"\x00" * 16, b"\x00" * 64])
async def test_session_token_hash_must_be_a_sha256_digest(
    db_session: AsyncSession, token_hash: bytes
) -> None:
    session = new_session(new_user())
    session.token_hash = token_hash
    db_session.add(session)

    await expect_violation(
        db_session,
        db_session.flush(),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_sessions_token_hash_sha256",
    )


async def test_session_must_expire_after_it_was_created(db_session: AsyncSession) -> None:
    db_session.add(new_session(new_user(), ttl=timedelta(hours=-1)))

    await expect_violation(
        db_session,
        db_session.flush(),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_sessions_expires_after_creation",
    )


async def test_session_ip_address_must_be_a_single_host(db_session: AsyncSession) -> None:
    user = new_user()
    db_session.add(user)
    await db_session.flush()

    await expect_violation(
        db_session,
        db_session.execute(
            insert(SESSIONS).values(
                user_id=user.id,
                token_hash=sha256("network"),
                expires_at=datetime.now(UTC) + timedelta(days=1),
                ip_address=ip_interface("10.0.0.1/24"),  # address with a netmask
            )
        ),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_sessions_ip_address_is_host",
    )


async def test_session_requires_an_existing_user(db_session: AsyncSession) -> None:
    await expect_violation(
        db_session,
        db_session.execute(
            insert(SESSIONS).values(
                user_id=uuid.uuid4(),
                token_hash=sha256("orphan"),
                expires_at=datetime.now(UTC) + timedelta(days=1),
            )
        ),
        sqlstate=FOREIGN_KEY_VIOLATION,
        constraint="fk_sessions_user_id_users",
    )


@pytest.mark.parametrize("sessions_loaded", [True, False])
async def test_deleting_a_user_deletes_their_sessions(
    db_session: AsyncSession, sessions_loaded: bool
) -> None:
    user = new_user()
    db_session.add_all([new_session(user, label="a"), new_session(user, label="b")])
    await db_session.flush()
    user_id = user.id
    if not sessions_loaded:
        # Typical request path: the user is loaded without its sessions, so the database's
        # ON DELETE CASCADE (not the ORM) has to remove them.
        db_session.expunge_all()
        user = await db_session.get_one(User, user_id)

    await db_session.delete(user)
    await db_session.flush()

    assert await count(db_session, UserSession, user_id) == 0


# ── Workspaces ────────────────────────────────────────────────


async def test_workspace_belongs_to_its_owner(db_session: AsyncSession) -> None:
    alice = new_user("alice@example.com")
    bob = new_user("bob@example.com", display_name="Bob")
    db_session.add_all(
        [
            Workspace(owner=alice, name="Alice's workspace"),
            Workspace(owner=bob, name="Bob's workspace"),
        ]
    )
    await db_session.flush()
    alice_id = alice.id
    db_session.expunge_all()

    loaded_alice = await db_session.scalar(
        select(User).where(User.id == alice_id).options(selectinload(User.workspaces))
    )
    assert loaded_alice is not None
    assert [w.name for w in loaded_alice.workspaces] == ["Alice's workspace"]

    workspace = await db_session.scalar(
        select(Workspace)
        .where(Workspace.owner_id == alice_id)
        .options(selectinload(Workspace.owner))
    )
    assert workspace is not None
    assert workspace.id.version == 7
    assert workspace.created_at.tzinfo is not None
    assert workspace.owner.email == "alice@example.com"


async def test_workspace_requires_an_existing_owner(db_session: AsyncSession) -> None:
    await expect_violation(
        db_session,
        db_session.execute(insert(WORKSPACES).values(owner_id=uuid.uuid4(), name="Orphan")),
        sqlstate=FOREIGN_KEY_VIOLATION,
        constraint="fk_workspaces_owner_id_users",
    )


@pytest.mark.parametrize("name", ["   ", " \t\n "])
async def test_workspace_name_cannot_be_blank(db_session: AsyncSession, name: str) -> None:
    db_session.add(Workspace(owner=new_user(), name=name))

    await expect_violation(
        db_session,
        db_session.flush(),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_workspaces_name_not_blank",
    )


@pytest.mark.parametrize("workspaces_loaded", [True, False])
async def test_a_user_who_owns_a_workspace_cannot_be_deleted_directly(
    db_session: AsyncSession, workspaces_loaded: bool
) -> None:
    """Account deletion must go through the service layer, which also removes stored media.
    The ORM must not null out owner_id either: the database RESTRICT has to be what fails."""
    user = new_user()
    db_session.add(Workspace(owner=user, name="Personal"))
    await db_session.flush()
    if not workspaces_loaded:
        user_id = user.id
        db_session.expunge_all()
        user = await db_session.get_one(User, user_id)

    await db_session.delete(user)
    await expect_violation(
        db_session,
        db_session.flush(),
        sqlstate=RESTRICT_VIOLATION,
        constraint="fk_workspaces_owner_id_users",
    )


async def test_relationships_must_be_loaded_explicitly(db_session: AsyncSession) -> None:
    user = new_user()
    db_session.add(Workspace(owner=user, name="Personal"))
    await db_session.flush()
    user_id = user.id
    db_session.expunge_all()

    loaded = await db_session.get_one(User, user_id)

    with pytest.raises(InvalidRequestError, match="lazy='raise'"):
        _ = loaded.workspaces
