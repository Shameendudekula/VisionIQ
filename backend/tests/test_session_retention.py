"""Session retention (security review F2): sessions are deleted 30 days after they expire or are
revoked, in bounded batches, from the notifier's hourly housekeeping. Runs on ``visioniq_test``.
"""

import threading
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from tests.auth_support import AuthApp, login, sign_up, sql
from tests.conftest import TEST_DATABASE_URL, LogReader
from tests.dispatch_support import ScriptedSender, make_dispatcher
from visioniq.modules.identity.retention import SESSION_RETENTION, prune_sessions

pytestmark = pytest.mark.integration

Sessions = sessionmaker[Session]
SENTINEL_IP = "203.0.113.77"
SENTINEL_AGENT = "SentinelAgent/9.9 (retention test)"


def add_user() -> uuid.UUID:
    (user_id,) = sql(
        "INSERT INTO users (id, email, password_hash, display_name, email_verified_at) VALUES "
        "(gen_random_uuid(), :e, '$argon2id$v=19$test', 'Retention', now()) RETURNING id",
        e=f"retention-{uuid.uuid4().hex[:8]}@example.com",
    )[0]
    return uuid.UUID(str(user_id))


def add_session(
    user_id: uuid.UUID, *, created: str, expires: str, revoked: str | None = None
) -> uuid.UUID:
    """A session with timestamps relative to the database clock (PostgreSQL intervals; a
    leading '-' means in the past, e.g. '-31 days')."""
    (session_id,) = sql(
        "INSERT INTO sessions (id, user_id, token_hash, created_at, expires_at, last_seen_at, "
        "revoked_at, ip_address, user_agent) VALUES (gen_random_uuid(), :u, "
        "sha256(gen_random_uuid()::text::bytea), now() + CAST(:c AS interval), "
        "now() + CAST(:x AS interval), now() + CAST(:c AS interval), "
        "now() + CAST(:r AS interval), :ip, :ua) RETURNING id",
        u=user_id,
        c=created,
        x=expires,
        r=revoked,
        ip=SENTINEL_IP,
        ua=SENTINEL_AGENT,
    )[0]
    return uuid.UUID(str(session_id))


def remaining() -> set[uuid.UUID]:
    return {uuid.UUID(str(row[0])) for row in sql("SELECT id FROM sessions")}


def prune_once(sessions: Sessions, batch: int = 100) -> int:
    with sessions.begin() as session:
        return prune_sessions(session, batch=batch)


@pytest.fixture
def user(sessions: Sessions) -> uuid.UUID:
    return add_user()


def test_the_retention_period_is_30_days() -> None:
    assert SESSION_RETENTION.days == 30


def test_an_expired_session_older_than_30_days_is_deleted(
    sessions: Sessions, user: uuid.UUID
) -> None:
    old = add_session(user, created="-40 days", expires="-31 days")
    assert prune_once(sessions) == 1
    assert old not in remaining()


def test_an_expired_session_within_30_days_is_kept(sessions: Sessions, user: uuid.UUID) -> None:
    kept = add_session(user, created="-36 days", expires="-29 days")
    assert prune_once(sessions) == 0
    assert kept in remaining()


def test_a_session_revoked_more_than_30_days_ago_is_deleted(
    sessions: Sessions, user: uuid.UUID
) -> None:
    # Expired only 26 days ago (kept by the expiry rule), revoked 31 days ago: deleted.
    revoked = add_session(user, created="-33 days", expires="-26 days", revoked="-31 days")
    assert prune_once(sessions) == 1
    assert revoked not in remaining()


def test_a_recently_revoked_session_is_kept(sessions: Sessions, user: uuid.UUID) -> None:
    kept = add_session(user, created="-2 days", expires="5 days", revoked="-1 day")
    assert prune_once(sessions) == 0
    assert kept in remaining()


def test_active_sessions_are_never_deleted(sessions: Sessions, user: uuid.UUID) -> None:
    fresh = add_session(user, created="-1 hour", expires="7 days")
    long_lived = add_session(user, created="-29 days", expires="1 day")  # old but still valid
    idle = add_session(user, created="-6 days", expires="1 day")  # idle-timed-out, not expired
    assert prune_once(sessions) == 0
    assert {fresh, long_lived, idle} <= remaining()


def test_the_boundary_is_exactly_30_days(sessions: Sessions, user: uuid.UUID) -> None:
    # PostgreSQL applies a sign to each unit separately: '-30 days -1 hour' is 30 days and 1
    # hour ago, whereas '-30 days 1 hour' would be 29 days and 23 hours ago.
    just_outside = add_session(user, created="-40 days", expires="-30 days -1 hour")
    just_inside = add_session(user, created="-40 days", expires="-29 days -23 hours")
    revoked_inside = add_session(
        user, created="-5 days", expires="2 days", revoked="-29 days -23 hours"
    )
    revoked_outside = add_session(
        user, created="-35 days", expires="-28 days", revoked="-30 days -1 hour"
    )
    assert prune_once(sessions) == 2
    assert {just_outside, revoked_outside}.isdisjoint(remaining())
    assert {just_inside, revoked_inside} <= remaining()


def test_each_call_deletes_at_most_one_batch(sessions: Sessions, user: uuid.UUID) -> None:
    for _ in range(5):
        add_session(user, created="-40 days", expires="-31 days")
    active = add_session(user, created="-1 hour", expires="7 days")
    assert [prune_once(sessions, batch=2) for _ in range(4)] == [2, 2, 1, 0]
    assert remaining() == {active}


def test_the_batch_must_be_positive(sessions: Sessions) -> None:
    with sessions.begin() as session, pytest.raises(ValueError, match="batch"):
        prune_sessions(session, batch=0)


def test_housekeeping_prunes_all_in_batches_and_is_safe_to_repeat(
    sessions: Sessions, user: uuid.UUID
) -> None:
    for _ in range(7):
        add_session(user, created="-40 days", expires="-31 days")
    kept = add_session(user, created="-2 days", expires="5 days", revoked="-1 day")
    dispatcher = make_dispatcher(sessions, ScriptedSender())

    first = dispatcher.housekeeping(batch=3)
    second = dispatcher.housekeeping(batch=3)

    assert (first.sessions_pruned, second.sessions_pruned) == (7, 0)
    assert remaining() == {kept}


def test_concurrent_housekeeping_runs_delete_each_session_once(
    sessions: Sessions, user: uuid.UUID
) -> None:
    for _ in range(60):
        add_session(user, created="-40 days", expires="-31 days")
    active = add_session(user, created="-1 hour", expires="7 days")
    totals: list[int] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            total = 0
            while deleted := prune_once(sessions, batch=5):
                total += deleted
            totals.append(total)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert errors == []
    assert sum(totals) == 60
    assert remaining() == {active}


def test_a_session_in_use_by_another_transaction_is_skipped_not_waited_for(
    sessions: Sessions, user: uuid.UUID
) -> None:
    locked = add_session(user, created="-40 days", expires="-31 days")
    other = add_session(user, created="-40 days", expires="-31 days")
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(
                text("SELECT 1 FROM sessions WHERE id = :id FOR UPDATE"), {"id": locked}
            )
            assert prune_once(sessions) == 1  # returns at once; the locked row is skipped
            assert remaining() == {locked}  # read on another connection, so still visible
        assert prune_once(sessions) == 1  # deleted by a later run
    finally:
        engine.dispose()
    assert remaining() == set()
    assert other not in remaining()


def test_housekeeping_logs_only_counts(
    sessions: Sessions, user: uuid.UUID, json_logs: LogReader
) -> None:
    deleted = add_session(user, created="-40 days", expires="-31 days")
    make_dispatcher(sessions, ScriptedSender()).housekeeping()
    logs = json_logs()
    [event] = [line for line in logs if line.get("event") == "housekeeping_pruned"]
    assert event["sessions"] == 1
    rendered = repr(logs)
    for secret in (str(deleted), SENTINEL_IP, SENTINEL_AGENT):
        assert secret not in rendered


async def test_a_signed_in_user_is_unaffected_by_housekeeping(
    auth_app: AuthApp, sessions: Sessions
) -> None:
    email = "still-signed-in@example.com"
    await sign_up(auth_app.client, email)
    assert (await login(auth_app.client, email)).status_code == 200
    (user_id,) = sql("SELECT id FROM users WHERE email = :e", e=email)[0]
    old = add_session(uuid.UUID(str(user_id)), created="-40 days", expires="-31 days")

    report = make_dispatcher(sessions, ScriptedSender()).housekeeping()

    assert report.sessions_pruned == 1
    assert old not in remaining()
    assert (await auth_app.client.get("/api/v1/auth/me")).status_code == 200
