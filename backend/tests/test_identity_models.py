"""Unit tests for identity model metadata (no database required)."""

from typing import Any

import pytest
from sqlalchemy import ForeignKeyConstraint, LargeBinary, Table, UniqueConstraint
from sqlalchemy.dialects.postgresql import CITEXT, INET
from sqlalchemy.orm import configure_mappers

import visioniq.db.all_models  # noqa: F401 - the module Alembic imports to discover models
from visioniq.db.base import Base
from visioniq.modules.identity.models import (
    PendingRegistration,
    User,
    UserSession,
    Workspace,
    normalize_email,
)


def _table(name: str) -> Table:
    return Base.metadata.tables[name]


def _constraint_names(table: Table) -> set[str]:
    names = {str(c.name) for c in table.constraints}
    names |= {str(i.name) for i in table.indexes}
    return names


def test_identity_tables_are_registered_for_alembic() -> None:
    configure_mappers()  # fails if any relationship is misconfigured

    assert {"users", "sessions", "workspaces"} <= set(Base.metadata.tables)
    assert User.__table__ is _table("users")
    assert UserSession.__table__ is _table("sessions")
    assert Workspace.__table__ is _table("workspaces")


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        (
            "users",
            {
                "pk_users",
                "uq_users_email",
                "ck_users_email_format",
                "ck_users_password_hash_argon2id",
                "ck_users_display_name_not_blank",
            },
        ),
        (
            "sessions",
            {
                "pk_sessions",
                "uq_sessions_token_hash",
                "fk_sessions_user_id_users",
                "ck_sessions_token_hash_sha256",
                "ck_sessions_expires_after_creation",
                "ck_sessions_ip_address_is_host",
                "ix_sessions_user_id",
                "ix_sessions_expires_at",
            },
        ),
        (
            "workspaces",
            {
                "pk_workspaces",
                "fk_workspaces_owner_id_users",
                "ck_workspaces_name_not_blank",
                "ix_workspaces_owner_id",
            },
        ),
    ],
)
def test_constraints_and_indexes_follow_the_naming_convention(
    table: str, expected: set[str]
) -> None:
    assert _constraint_names(_table(table)) == expected


@pytest.mark.parametrize(
    ("table", "required", "optional"),
    [
        (
            "users",
            {"id", "email", "password_hash", "display_name", "is_active", "created_at", "theme"},
            {"last_login_at", "email_verified_at"},
        ),
        (
            "sessions",
            {"id", "user_id", "token_hash", "created_at", "expires_at", "last_seen_at"},
            {"revoked_at", "ip_address", "user_agent"},
        ),
        ("workspaces", {"id", "owner_id", "name", "created_at"}, set()),
        (
            "pending_registrations",
            {"id", "email", "created_at", "last_requested_at", "expires_at"},
            {"reset_user_id"},
        ),
        (
            "email_verification_tokens",
            {
                "id",
                "registration_id",
                "outbox_event_id",
                "email",
                "token_hash",
                "created_at",
                "expires_at",
            },
            set(),
        ),
        (
            "email_outbox",
            {"id", "kind", "status", "attempts", "next_attempt_at", "created_at"},
            {
                "registration_id",
                "lease_token",
                "lease_expires_at",
                "last_error",
                "sent_at",
                "finished_at",
            },
        ),
    ],
)
def test_required_and_optional_columns(table: str, required: set[str], optional: set[str]) -> None:
    columns = _table(table).columns

    assert {c.name for c in columns if not c.nullable} == required
    assert {c.name for c in columns if c.nullable} == optional


def test_column_types_carry_the_security_relevant_semantics() -> None:
    assert isinstance(_table("users").c.email.type, CITEXT)
    assert isinstance(_table("sessions").c.token_hash.type, LargeBinary)
    assert isinstance(_table("sessions").c.ip_address.type, INET)


def test_unique_constraints_cover_email_and_token_hash() -> None:
    def unique_columns(table: Table) -> set[tuple[str, ...]]:
        return {
            tuple(col.name for col in c.columns)
            for c in table.constraints
            if isinstance(c, UniqueConstraint)
        }

    assert unique_columns(_table("users")) == {("email",)}
    assert unique_columns(_table("sessions")) == {("token_hash",)}
    assert unique_columns(_table("workspaces")) == set()


@pytest.mark.parametrize(
    ("table", "column", "ondelete"),
    [("sessions", "user_id", "CASCADE"), ("workspaces", "owner_id", "RESTRICT")],
)
def test_foreign_keys_reference_users_with_deliberate_delete_rules(
    table: str, column: str, ondelete: str
) -> None:
    foreign_keys = [c for c in _table(table).constraints if isinstance(c, ForeignKeyConstraint)]

    assert len(foreign_keys) == 1
    fk = foreign_keys[0]
    assert [c.name for c in fk.columns] == [column]
    assert fk.referred_table.name == "users"
    assert fk.ondelete == ondelete


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("alice@example.com", "alice@example.com"),
        ("  Alice@Example.COM \n", "alice@example.com"),
        ("BOB+tag@Sub.Example.org", "bob+tag@sub.example.org"),
    ],
)
def test_email_is_normalized_on_assignment(raw: str, normalized: str) -> None:
    assert normalize_email(raw) == normalized
    assert User(email=raw).email == normalized

    user = User(email="placeholder@example.com")
    user.email = raw
    assert user.email == normalized


def test_relationships_refuse_implicit_lazy_loading() -> None:
    lazy: dict[str, Any] = {
        "User.sessions": User.sessions.property.lazy,
        "User.workspaces": User.workspaces.property.lazy,
        "UserSession.user": UserSession.user.property.lazy,
        "Workspace.owner": Workspace.owner.property.lazy,
    }

    assert set(lazy.values()) == {"raise"}


def test_credentials_are_copied_from_a_user_without_exposing_the_hash() -> None:
    from visioniq.core.ids import uuid7
    from visioniq.modules.identity.admission import UserCredentials

    user = User(email="a@example.test", password_hash="$argon2id$x", display_name="A")
    user.id = uuid7()
    user.is_active = True

    credentials = UserCredentials.of(user)

    assert (credentials.id, credentials.password_hash, credentials.is_active) == (
        user.id,
        "$argon2id$x",
        True,
    )
    assert "$argon2id$x" not in repr(credentials)


def test_verification_tables_store_no_password_display_name_or_raw_token() -> None:
    """Option B: a pending registration holds only the address; tokens are stored as hashes."""
    assert set(_table("pending_registrations").c.keys()) == {
        "id",
        "email",
        "created_at",
        "last_requested_at",
        "reset_user_id",
        "expires_at",
    }
    token_columns = set(_table("email_verification_tokens").c.keys())
    assert "token" not in token_columns
    assert isinstance(_table("email_verification_tokens").c.token_hash.type, LargeBinary)
    # Outbox rows carry no address, token or link.
    assert not {"email", "token", "token_hash", "link", "body"} & set(
        _table("email_outbox").c.keys()
    )


def test_pending_registration_email_is_normalised() -> None:
    assert PendingRegistration(email="  Alice@Example.COM ").email == "alice@example.com"
