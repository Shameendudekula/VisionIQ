"""Identity tables: users, sessions and workspaces (Phase 2.1); pending registrations and
email-verification tokens (Phase 2.3, ADR-0010).

Design notes (see docs/database-design.md and docs/decisions/0009-case-insensitive-email.md):

- ``users.email`` is ``CITEXT`` with a unique constraint, so uniqueness *and* every equality lookup
  are case-insensitive at the database level, even for code paths that bypass the ORM. Values are
  additionally normalised (trimmed, lower-cased) on assignment for consistent storage and display.
- ``users.password_hash`` must be an Argon2id PHC string; a CHECK constraint makes storing a
  plaintext password impossible rather than merely discouraged.
- ``sessions.token_hash`` holds SHA-256(token) — exactly 32 bytes, enforced. The raw token exists
  only in the user's cookie, so a database leak does not yield usable sessions.
- ``sessions.user_id`` cascades on delete (sessions own no external resources).
  ``workspaces.owner_id`` RESTRICTs: deleting an account must go through the service layer, which
  also removes the workspace's stored media; a silent cascade would orphan files in storage.
- Relationships use ``lazy="raise"``: under asyncio an implicit lazy load is an error anyway, and
  failing loudly forces explicit eager loading (``selectinload``) at the query site.
- No ``__repr__`` is defined that could print a password or token hash into logs.
- ``users.email_verified_at``: signing in requires it to be set *and* ``is_active``. Users are only
  ever created by email verification, which sets it in the same transaction.
- ``pending_registrations`` holds an address that asked to register and nothing else: no password
  and no display name (both are chosen when the emailed link is used). It expires 7 days after the
  latest request.
- ``email_verification_tokens.token_hash`` is SHA-256 of a token created by the email dispatcher;
  the raw token exists only in the dispatcher's memory and the email. Tokens are deleted with
  their registration (verification or expiry), which makes them single-use.
"""

import uuid
from datetime import datetime
from ipaddress import IPv4Address, IPv6Address

from sqlalchemy import CheckConstraint, ForeignKey, LargeBinary, String, Text, func, true
from sqlalchemy.dialects.postgresql import CITEXT, INET
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from visioniq.db.base import Base
from visioniq.db.columns import CreatedAt, UUIDPrimaryKey

EMAIL_MAX_LENGTH = 254  # RFC 5321 forward-path limit for an address
DISPLAY_NAME_MAX_LENGTH = 100
WORKSPACE_NAME_MAX_LENGTH = 100
USER_AGENT_MAX_LENGTH = 512  # callers truncate longer values before storing
SESSION_TOKEN_HASH_BYTES = 32  # SHA-256 digest size
VERIFICATION_TOKEN_HASH_BYTES = 32  # SHA-256 digest size
PASSWORD_HASH_PREFIX = "$argon2id$"  # noqa: S105 - algorithm identifier, not a secret
_HAS_NON_SPACE = "[^[:space:]]"  # POSIX regex: matches if any non-whitespace character exists


_EMAIL_FORMAT = f"char_length(email) <= {EMAIL_MAX_LENGTH} AND strpos(email, '@') > 1"


def normalize_email(value: str) -> str:
    """Canonical stored form of an email address: surrounding whitespace removed, lower-cased.

    Uniqueness does not depend on this (CITEXT enforces it); it keeps stored values consistent.
    Syntax validation happens at the API boundary (Phase 2.2), not here.
    """
    return value.strip().lower()


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(_EMAIL_FORMAT, name="email_format"),
        CheckConstraint(
            f"starts_with(password_hash, '{PASSWORD_HASH_PREFIX}')",
            name="password_hash_argon2id",
        ),
        # At least one non-whitespace character (btrim() would only strip spaces, not tabs).
        CheckConstraint(f"display_name ~ '{_HAS_NON_SPACE}'", name="display_name_not_blank"),
    )

    id: Mapped[UUIDPrimaryKey]
    email: Mapped[str] = mapped_column(CITEXT(), unique=True)
    password_hash: Mapped[str] = mapped_column(Text())
    display_name: Mapped[str] = mapped_column(String(DISPLAY_NAME_MAX_LENGTH))
    theme: Mapped[str] = mapped_column(String(5), server_default="dark")
    is_active: Mapped[bool] = mapped_column(server_default=true())
    created_at: Mapped[CreatedAt]
    last_login_at: Mapped[datetime | None]
    # Set when the address was proven by an emailed link; NULL accounts cannot sign in.
    email_verified_at: Mapped[datetime | None]

    # Sessions live and die with their user: the ORM deletes loaded ones, the database's
    # ON DELETE CASCADE removes the rest without loading them (passive_deletes).
    sessions: Mapped[list["UserSession"]] = relationship(
        back_populates="user", lazy="raise", cascade="all, delete-orphan", passive_deletes=True
    )
    # passive_deletes="all": never let the ORM null out owner_id; the database RESTRICT decides.
    workspaces: Mapped[list["Workspace"]] = relationship(
        back_populates="owner", lazy="raise", passive_deletes="all"
    )

    @validates("email")
    def _normalize_email(self, _key: str, value: str) -> str:
        return normalize_email(value)


class UserSession(Base):
    """A login session. Named ``UserSession`` to avoid confusion with SQLAlchemy's ``Session``."""

    __tablename__ = "sessions"
    __table_args__ = (
        CheckConstraint(
            f"octet_length(token_hash) = {SESSION_TOKEN_HASH_BYTES}", name="token_hash_sha256"
        ),
        CheckConstraint("expires_at > created_at", name="expires_after_creation"),
        # A client address, never a network: guarantees values load as IPv4Address/IPv6Address.
        CheckConstraint(
            "ip_address IS NULL OR masklen(ip_address) = "
            "CASE WHEN family(ip_address) = 4 THEN 32 ELSE 128 END",
            name="ip_address_is_host",
        ),
    )

    id: Mapped[UUIDPrimaryKey]
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    token_hash: Mapped[bytes] = mapped_column(LargeBinary(), unique=True)
    created_at: Mapped[CreatedAt]
    # Absolute timeout; idle timeout is evaluated from last_seen_at by the session service.
    expires_at: Mapped[datetime] = mapped_column(index=True)
    last_seen_at: Mapped[datetime] = mapped_column(server_default=func.now())
    revoked_at: Mapped[datetime | None]
    # psycopg returns INET values as ipaddress objects.
    ip_address: Mapped[IPv4Address | IPv6Address | None] = mapped_column(INET())
    user_agent: Mapped[str | None] = mapped_column(String(USER_AGENT_MAX_LENGTH))

    user: Mapped[User] = relationship(back_populates="sessions", lazy="raise")


class Workspace(Base):
    """Container for all user-owned data. Each user receives one personal workspace at
    registration (Phase 2.2); membership for teams can be added later without migrating
    every data table, because data hangs off ``workspace_id``."""

    __tablename__ = "workspaces"
    __table_args__ = (CheckConstraint(f"name ~ '{_HAS_NON_SPACE}'", name="name_not_blank"),)

    id: Mapped[UUIDPrimaryKey]
    owner_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), index=True
    )
    name: Mapped[str] = mapped_column(String(WORKSPACE_NAME_MAX_LENGTH))
    created_at: Mapped[CreatedAt]

    owner: Mapped[User] = relationship(back_populates="workspaces", lazy="raise")


class PendingRegistration(Base):
    """An address that asked to register but has not used its emailed link yet."""

    __tablename__ = "pending_registrations"
    __table_args__ = (
        CheckConstraint(_EMAIL_FORMAT, name="email_format"),
        CheckConstraint("expires_at > created_at", name="expires_after_creation"),
    )

    id: Mapped[UUIDPrimaryKey]
    email: Mapped[str] = mapped_column(CITEXT(), unique=True)
    created_at: Mapped[CreatedAt]
    reset_user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT")
    )
    last_requested_at: Mapped[datetime] = mapped_column(server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(index=True)

    @validates("email")
    def _normalize_email(self, _key: str, value: str) -> str:
        return normalize_email(value)


class EmailVerificationToken(Base):
    """SHA-256 of one emailed verification token, bound to its registration, the outbox event
    that sent it and the address it was sent to. Every send attempt creates its own token."""

    __tablename__ = "email_verification_tokens"
    __table_args__ = (
        CheckConstraint(
            f"octet_length(token_hash) = {VERIFICATION_TOKEN_HASH_BYTES}",
            name="token_hash_sha256",
        ),
        CheckConstraint("expires_at > created_at", name="expires_after_creation"),
        CheckConstraint(_EMAIL_FORMAT, name="email_format"),
    )

    id: Mapped[UUIDPrimaryKey]
    registration_id: Mapped[uuid.UUID] = mapped_column(
        # Named explicitly: the conventional name exceeds PostgreSQL's 63-character limit.
        ForeignKey(
            "pending_registrations.id",
            ondelete="CASCADE",
            name="fk_email_verification_tokens_registration_id",
        ),
        index=True,
    )
    outbox_event_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("email_outbox.id", ondelete="CASCADE"), index=True
    )
    email: Mapped[str] = mapped_column(CITEXT())
    token_hash: Mapped[bytes] = mapped_column(LargeBinary(), unique=True)
    created_at: Mapped[CreatedAt]
    expires_at: Mapped[datetime]
