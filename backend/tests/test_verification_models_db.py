"""Integration tests: email-verification and outbox constraints in PostgreSQL.

Every rule the dispatcher and the API rely on is enforced by the database itself; these tests use
Core INSERTs where possible so ORM defaults cannot mask a missing constraint. Each test asserts
the exact SQLSTATE and constraint name. Writes are rolled back (``db_session``).
"""

import hashlib
import uuid
from typing import Any

import pytest
from sqlalchemy import delete, func, insert, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_identity_models_db import (
    CHECK_VIOLATION,
    NOT_NULL_VIOLATION,
    UNIQUE_VIOLATION,
    expect_violation,
)
from visioniq.db.base import Base
from visioniq.modules.notifications.models import OUTBOX_MAX_ATTEMPTS

pytestmark = pytest.mark.integration

REGISTRATIONS = Base.metadata.tables["pending_registrations"]
TOKENS = Base.metadata.tables["email_verification_tokens"]
OUTBOX = Base.metadata.tables["email_outbox"]


async def new_registration(db: AsyncSession, email: str = "pending@example.com") -> uuid.UUID:
    registration_id = uuid.uuid4()
    await db.execute(
        insert(REGISTRATIONS).values(
            id=registration_id, email=email, expires_at=func.now() + text("interval '7 days'")
        )
    )
    return registration_id


async def new_event(
    db: AsyncSession, registration_id: uuid.UUID | None, **values: Any
) -> uuid.UUID:
    event_id = uuid.uuid4()
    row: dict[str, Any] = {
        "id": event_id,
        "kind": "verify_registration",
        "registration_id": registration_id,
    }
    await db.execute(insert(OUTBOX).values(**(row | values)))
    return event_id


async def new_token(
    db: AsyncSession,
    registration_id: uuid.UUID,
    event_id: uuid.UUID,
    label: str = "t1",
    **values: Any,
) -> None:
    row: dict[str, Any] = {
        "id": uuid.uuid4(),
        "registration_id": registration_id,
        "outbox_event_id": event_id,
        "email": "pending@example.com",
        "token_hash": hashlib.sha256(label.encode()).digest(),
        "expires_at": func.now() + text("interval '24 hours'"),
    }
    await db.execute(insert(TOKENS).values(**(row | values)))


def sending(**overrides: Any) -> dict[str, Any]:
    return {
        "status": "sending",
        "lease_token": uuid.uuid4(),
        "lease_expires_at": func.now() + text("interval '120 seconds'"),
        "attempts": 1,
    } | overrides


def finished(status: str, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {"status": status, "finished_at": func.now()}
    if status == "sent":
        values["sent_at"] = func.now()
    return values | overrides


# ── pending_registrations ─────────────────────────────────────


async def test_registration_email_is_unique_case_insensitively(db_session: AsyncSession) -> None:
    await new_registration(db_session, "pending@example.com")
    await expect_violation(
        db_session,
        new_registration(db_session, "PENDING@Example.com"),
        sqlstate=UNIQUE_VIOLATION,
        constraint="uq_pending_registrations_email",
    )


@pytest.mark.parametrize("email", ["no-at-sign", "@example.com", "x" * 250 + "@ex.com"])
async def test_registration_email_format_is_enforced(db_session: AsyncSession, email: str) -> None:
    await expect_violation(
        db_session,
        new_registration(db_session, email),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_pending_registrations_email_format",
    )


async def test_registration_must_expire_after_creation(db_session: AsyncSession) -> None:
    await expect_violation(
        db_session,
        db_session.execute(
            insert(REGISTRATIONS).values(
                id=uuid.uuid4(), email="a@example.com", expires_at=func.now()
            )
        ),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_pending_registrations_expires_after_creation",
    )


# ── email_verification_tokens ─────────────────────────────────


async def test_token_hash_must_be_32_bytes(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    event = await new_event(db_session, registration)
    await expect_violation(
        db_session,
        new_token(db_session, registration, event, token_hash=b"raw-token-not-a-hash"),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_verification_tokens_token_hash_sha256",
    )


async def test_token_hash_is_unique(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    event = await new_event(db_session, registration)
    await new_token(db_session, registration, event, "same")
    await expect_violation(
        db_session,
        new_token(db_session, registration, event, "same"),
        sqlstate=UNIQUE_VIOLATION,
        constraint="uq_email_verification_tokens_token_hash",
    )


async def test_token_must_expire_after_creation(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    event = await new_event(db_session, registration)
    await expect_violation(
        db_session,
        new_token(db_session, registration, event, expires_at=func.now()),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_verification_tokens_expires_after_creation",
    )


async def test_tokens_are_deleted_with_their_registration(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    event = await new_event(db_session, registration, **finished("sent"))
    await new_token(db_session, registration, event)

    await db_session.execute(delete(REGISTRATIONS).where(REGISTRATIONS.c.id == registration))

    assert await db_session.scalar(select(func.count()).select_from(TOKENS)) == 0
    # The finished event is kept, unlinked: it holds no personal data.
    kept = (await db_session.execute(select(OUTBOX).where(OUTBOX.c.id == event))).one()
    assert kept.registration_id is None
    assert kept.status == "sent"


async def test_tokens_are_deleted_with_their_event(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    event = await new_event(db_session, registration, **finished("sent"))
    await new_token(db_session, registration, event)
    await db_session.execute(delete(OUTBOX).where(OUTBOX.c.id == event))
    assert await db_session.scalar(select(func.count()).select_from(TOKENS)) == 0


# ── email_outbox ──────────────────────────────────────────────


async def test_a_new_event_defaults_to_pending_and_due(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    event = await new_event(db_session, registration)
    row = (await db_session.execute(select(OUTBOX).where(OUTBOX.c.id == event))).one()
    assert (row.status, row.attempts, row.lease_token, row.finished_at) == (
        "pending",
        0,
        None,
        None,
    )
    assert row.next_attempt_at is not None


async def test_a_registration_has_at_most_one_active_event(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    await new_event(db_session, registration)
    await expect_violation(
        db_session,
        new_event(db_session, registration, **sending()),
        sqlstate=UNIQUE_VIOLATION,
        constraint="uq_email_outbox_active_registration",
    )


async def test_finished_events_do_not_block_a_new_active_event(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    for status in ("sent", "failed", "cancelled"):
        await new_event(db_session, registration, **finished(status))
    await new_event(db_session, registration)


async def test_deleting_a_registration_with_an_active_event_is_refused(
    db_session: AsyncSession,
) -> None:
    """Every deletion path (verification, expiry) must cancel the active event first."""
    registration = await new_registration(db_session)
    await new_event(db_session, registration, **sending())
    await expect_violation(
        db_session,
        db_session.execute(delete(REGISTRATIONS).where(REGISTRATIONS.c.id == registration)),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_outbox_active_has_registration",
    )


@pytest.mark.parametrize("status", ["pending", "sending"])
async def test_active_events_require_a_registration(db_session: AsyncSession, status: str) -> None:
    values = sending() if status == "sending" else {}
    await expect_violation(
        db_session,
        new_event(db_session, None, **values),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_outbox_active_has_registration",
    )


@pytest.mark.parametrize(
    "values",
    [
        {"status": "sending"},  # no lease
        sending(lease_token=None),
        sending(lease_expires_at=None),
        {"lease_token": uuid.uuid4(), "lease_expires_at": func.now()},  # pending with a lease
    ],
)
async def test_a_lease_exists_exactly_while_sending(
    db_session: AsyncSession, values: dict[str, Any]
) -> None:
    registration = await new_registration(db_session)
    await expect_violation(
        db_session,
        new_event(db_session, registration, **values),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_outbox_lease_iff_sending",
    )


@pytest.mark.parametrize(
    "values",
    [
        {"status": "failed"},  # terminal without finished_at
        {"finished_at": func.now()},  # pending with finished_at
    ],
)
async def test_finished_at_is_set_exactly_for_terminal_events(
    db_session: AsyncSession, values: dict[str, Any]
) -> None:
    registration = await new_registration(db_session)
    await expect_violation(
        db_session,
        new_event(db_session, registration, **values),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_outbox_finished_iff_terminal",
    )


@pytest.mark.parametrize(
    "values",
    [
        {"status": "sent", "finished_at": func.now()},  # sent without sent_at
        {"status": "failed", "finished_at": func.now(), "sent_at": func.now()},
    ],
)
async def test_sent_at_is_set_exactly_for_sent_events(
    db_session: AsyncSession, values: dict[str, Any]
) -> None:
    registration = await new_registration(db_session)
    await expect_violation(
        db_session,
        new_event(db_session, registration, **values),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_outbox_sent_iff_sent_at",
    )


@pytest.mark.parametrize("attempts", [-1, OUTBOX_MAX_ATTEMPTS + 1])
async def test_attempts_stay_within_the_limit(db_session: AsyncSession, attempts: int) -> None:
    registration = await new_registration(db_session)
    await expect_violation(
        db_session,
        new_event(db_session, registration, attempts=attempts),
        sqlstate=CHECK_VIOLATION,
        constraint="ck_email_outbox_attempts_within_limit",
    )


async def test_attempts_may_reach_exactly_the_limit(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    await new_event(db_session, registration, attempts=OUTBOX_MAX_ATTEMPTS)


@pytest.mark.parametrize(
    ("column", "value", "constraint"),
    [
        ("kind", "password_reset", "ck_email_outbox_kind_valid"),
        ("status", "queued", "ck_email_outbox_status_valid"),
        ("last_error", "550 alice@example.com", "ck_email_outbox_last_error_valid"),
    ],
)
async def test_categorical_columns_are_constrained(
    db_session: AsyncSession, column: str, value: str, constraint: str
) -> None:
    registration = await new_registration(db_session)
    await expect_violation(
        db_session,
        new_event(db_session, registration, **{column: value}),
        sqlstate=CHECK_VIOLATION,
        constraint=constraint,
    )


async def test_event_kind_is_required(db_session: AsyncSession) -> None:
    registration = await new_registration(db_session)
    await expect_violation(
        db_session,
        new_event(db_session, registration, kind=None),
        sqlstate=NOT_NULL_VIOLATION,
        column="kind",
    )


async def test_cancelling_then_deleting_keeps_the_event_without_a_link(
    db_session: AsyncSession,
) -> None:
    registration = await new_registration(db_session)
    event = await new_event(db_session, registration, **sending())
    await new_token(db_session, registration, event)

    await db_session.execute(
        update(OUTBOX)
        .where(OUTBOX.c.id == event)
        .values(status="cancelled", lease_token=None, lease_expires_at=None, finished_at=func.now())
    )
    await db_session.execute(delete(REGISTRATIONS).where(REGISTRATIONS.c.id == registration))

    row = (await db_session.execute(select(OUTBOX).where(OUTBOX.c.id == event))).one()
    assert (row.status, row.registration_id) == ("cancelled", None)
    assert await db_session.scalar(select(func.count()).select_from(TOKENS)) == 0


async def test_users_have_a_nullable_email_verified_at(db_session: AsyncSession) -> None:
    column = await db_session.scalar(
        text(
            "SELECT is_nullable || ':' || data_type FROM information_schema.columns "
            "WHERE table_name = 'users' AND column_name = 'email_verified_at'"
        )
    )
    assert column == "YES:timestamp with time zone"


async def test_attempt_limit_constant_matches_the_database(db_session: AsyncSession) -> None:
    definition = await db_session.scalar(
        text(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conname = 'ck_email_outbox_attempts_within_limit'"
        )
    )
    assert definition is not None
    assert f"<= {OUTBOX_MAX_ATTEMPTS}" in definition
