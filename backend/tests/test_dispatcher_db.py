"""The outbox dispatcher against PostgreSQL (``visioniq_test``): claims, tokens, retries, leases,
budget checks (R1-R6), lock-wait timing (L1-L6), housekeeping and concurrency.

A :class:`ScriptedSender` stands in for SMTP here (the SMTP child is covered in
test_smtp_child.py); everything else is the production dispatcher and SQL.
"""

import asyncio
import hashlib
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool, QueuePool

from tests.auth_support import AuthApp, login, register, sql, verify
from tests.conftest import TEST_DATABASE_URL, LogReader
from tests.dispatch_support import (
    SHORT_TIMING,
    Blocker,
    ScriptedSender,
    engine_of,
    event_state,
    make_dispatcher,
    new_registration,
    token_hashes,
    token_in,
)
from visioniq.core.security.opaque_tokens import parse_token
from visioniq.modules.notifications import dispatcher as dispatcher_module
from visioniq.modules.notifications import repository
from visioniq.modules.notifications.deadline import compute_send_deadline
from visioniq.modules.notifications.dispatcher import BACKOFF_S, backoff_delay
from visioniq.modules.notifications.email import compose_verification_email
from visioniq.modules.notifications.models import OUTBOX_MAX_ATTEMPTS, OutboxError
from visioniq.modules.notifications.results import SendOutcome, SendResult

pytestmark = pytest.mark.integration

Sessions = sessionmaker[Session]
EMAIL = "pending@example.com"


def sha256(token: str) -> bytes:
    raw = parse_token(token)
    assert raw is not None
    return hashlib.sha256(raw).digest()


def claim_now(sessions: Sessions, lease_s: float) -> repository.Claim:
    with sessions.begin() as session:
        claimed = repository.claim_one(session, lease_s=lease_s)
    assert claimed is not None
    return claimed


def shrink_lease(event_id: uuid.UUID, seconds: float) -> None:
    sql(
        "UPDATE email_outbox SET lease_expires_at = clock_timestamp() + make_interval(secs => :s) "
        "WHERE id = :id",
        s=seconds,
        id=event_id,
    )


def hold_row(table: str, row_id: uuid.UUID, seconds: float) -> threading.Event:
    """Lock one row FOR UPDATE on another connection for ``seconds``. Returns an event set once
    the lock is held."""
    held = threading.Event()

    def run() -> None:
        engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
        try:
            with engine.begin() as connection:
                connection.execute(
                    text(f"SELECT 1 FROM {table} WHERE id = :id FOR UPDATE"),  # noqa: S608
                    {"id": row_id},
                )
                held.set()
                time.sleep(seconds)
        finally:
            engine.dispose()

    threading.Thread(target=run, daemon=True).start()
    assert held.wait(5)
    return held


# Clock-rate drift between PostgreSQL and the local monotonic clock over a few seconds, plus
# timer resolution. Microseconds in practice; one millisecond is a generous allowance.
DRIFT_S = 0.001


def lease_bound(event_id: uuid.UUID) -> tuple[float, float, float]:
    """The test's own measurement: (t0, R_test, t1). The database read its clock at some local
    moment in [t0, t1], so the lease's true local expiry E lies in
    ``[t0 + R_test, t1 + R_test]`` — fixed by the measurement, however long the test then takes
    to assert (the time between measuring and asserting cannot loosen it)."""
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            t0 = time.monotonic()
            remaining = connection.execute(
                text(
                    "SELECT extract(epoch FROM lease_expires_at - clock_timestamp()) "
                    "FROM email_outbox WHERE id = :id"
                ),
                {"id": event_id},
            ).scalar_one()
            t1 = time.monotonic()
    finally:
        engine.dispose()
    return t0, float(remaining), t1


def assert_conservative(
    deadline_s: float,
    locked: repository.LockedForSend,
    measured: tuple[float, float, float],
    margin_s: float,
) -> None:
    """The deadline never exceeds the lease's true expiry minus the margin.

    E (true local expiry) satisfies ``m0 + R_d <= E <= m1 + R_d`` (the dispatcher's read) and
    ``t0 + R_t <= E <= t1 + R_t`` (the test's read). The dispatcher uses ``D = m0 + R_d - margin``
    at most, so ``D <= E - margin`` by construction. What a test can check soundly:

    1. ``D <= t1 + R_t - margin``: D does not exceed the latest possible expiry minus the margin;
    2. the dispatcher's expiry estimate agrees with the test's within both reads' uncertainty.

    A clock read taken before a 1 s lock wait would put D about 1 s too late and fail both by
    three orders of magnitude more than the allowances. (``D <= t0 + R_t - margin`` is *not* a
    sound check: both values are lower bounds of E, each loose by its own query latency.)
    """
    t0, remaining, t1 = measured
    assert t0 >= locked.m1  # the test measured after the dispatcher
    assert deadline_s <= t1 + remaining - margin_s + DRIFT_S
    dispatcher_estimate = locked.m0 + (locked.lease_expires_at - locked.db_now).total_seconds()
    assert t0 + remaining - (locked.m1 - locked.m0) - DRIFT_S <= dispatcher_estimate
    assert dispatcher_estimate <= t1 + remaining + DRIFT_S


def record_locks(monkeypatch: pytest.MonkeyPatch) -> list[repository.LockedForSend | None]:
    calls: list[repository.LockedForSend | None] = []
    original = repository.lock_for_send

    def recording(session: Session, claimed: repository.Claim) -> repository.LockedForSend | None:
        result = original(session, claimed)
        calls.append(result)
        return result

    monkeypatch.setattr(repository, "lock_for_send", recording)
    return calls


def between_checks(monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]) -> None:
    """Run ``action`` after check A has committed and before check B (the email is composed in
    between)."""

    def compose(**kwargs: Any) -> Any:
        action()
        return compose_verification_email(**kwargs)

    monkeypatch.setattr(
        "visioniq.modules.notifications.dispatcher.compose_verification_email", compose
    )


# ── Sending ───────────────────────────────────────────────────


def test_a_due_event_is_sent_with_a_hashed_sibling_token(sessions: Sessions) -> None:
    registration_id, event_id = new_registration()
    sender = ScriptedSender()

    assert make_dispatcher(sessions, sender).dispatch_once() == 1

    [(email, deadline)] = sender.calls
    assert email.rcpt_to == EMAIL
    token = token_in(email)
    assert token_hashes(registration_id) == [sha256(token)]  # the hash only, never the token
    assert token not in repr(sql("SELECT * FROM email_verification_tokens"))
    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["leased"], state["sent"]) == (
        "sent", 1, False, True,
    )  # fmt: skip
    (ttl_h,) = sql("SELECT extract(epoch FROM expires_at - created_at) / 3600 FROM "
                   "email_verification_tokens")[0]  # fmt: skip
    assert float(ttl_h) == 24.0
    assert deadline.budget_s == pytest.approx(60.0, abs=1.0)


def test_each_claim_takes_exactly_one_event(sessions: Sessions) -> None:
    events = [new_registration(f"user{n}@example.com")[1] for n in range(3)]
    sender = ScriptedSender()
    dispatcher = make_dispatcher(sessions, sender)

    assert dispatcher.dispatch_once() == 1
    states = [event_state(e) for e in events]
    assert [s["status"] for s in states].count("sent") == 1
    waiting = [s for s in states if s["status"] != "sent"]
    # The others were not claimed: no lease, no attempt used.
    assert [(s["status"], s["attempts"], s["leased"]) for s in waiting] == [
        ("pending", 0, False)
    ] * 2

    assert dispatcher.dispatch_once() == 1
    assert dispatcher.dispatch_once() == 1
    assert dispatcher.dispatch_once() == 0
    assert [(event_state(e)["status"], event_state(e)["attempts"]) for e in events] == [
        ("sent", 1)
    ] * 3


def test_a_slow_send_does_not_use_up_the_next_events_lease(sessions: Sessions) -> None:
    """With one event per claim, the next event's lease starts only when it is claimed, so it
    still gets the full send budget after a slow send (with batched claims it would have lost
    2.5 s of its 6 s lease, leaving 1.5 s of budget instead of 3 s)."""
    first, second = (new_registration(f"slow{n}@example.com")[1] for n in range(2))
    sender = ScriptedSender(on_send=lambda *_: time.sleep(2.5))
    dispatcher = make_dispatcher(sessions, sender, SHORT_TIMING)

    assert dispatcher.dispatch_once() == 1
    assert dispatcher.dispatch_once() == 1

    budgets = [deadline.budget_s for _email, deadline in sender.calls]
    assert len(budgets) == 2
    for budget in budgets:
        assert budget == pytest.approx(SHORT_TIMING.send_budget_s, abs=0.2)
    for event_id in (first, second):
        state = event_state(event_id)
        assert (state["status"], state["attempts"], state["last_error"]) == ("sent", 1, None)


def test_the_claim_query_takes_one_event_and_skips_locked_rows() -> None:
    sql_text = " ".join(str(repository.CLAIM_SQL).split())
    assert "LIMIT 1 FOR UPDATE SKIP LOCKED" in sql_text
    assert ":batch" not in sql_text


def test_nothing_due_means_nothing_claimed(sessions: Sessions) -> None:
    _, event_id = new_registration()
    sql("UPDATE email_outbox SET next_attempt_at = now() + interval '1 minute'")
    sender = ScriptedSender()
    assert make_dispatcher(sessions, sender).dispatch_once() == 0
    assert sender.calls == []
    assert event_state(event_id)["attempts"] == 0


def test_a_permanent_refusal_fails_the_event(sessions: Sessions) -> None:
    _, event_id = new_registration()
    sender = ScriptedSender([SendResult(SendOutcome.PERMANENT, OutboxError.PERMANENT)])
    make_dispatcher(sessions, sender).dispatch_once()
    state = event_state(event_id)
    assert (state["status"], state["last_error"], state["finished"]) == (
        "failed",
        "permanent",
        True,
    )


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (SendResult(SendOutcome.TEMPORARY, OutboxError.TIMEOUT), "timeout"),
        (SendResult(SendOutcome.UNKNOWN, OutboxError.UNKNOWN), "unknown"),
    ],
)
def test_temporary_and_unknown_outcomes_back_off(
    sessions: Sessions, result: SendResult, error: str
) -> None:
    registration_id, event_id = new_registration()
    sender = ScriptedSender([result])
    dispatcher = make_dispatcher(sessions, sender)
    dispatcher.dispatch_once()

    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["last_error"]) == ("pending", 1, error)
    low, high = BACKOFF_S[0] * 0.8, BACKOFF_S[0] * 1.2
    assert low - 1 <= float(state["due_in_s"]) <= high  # type: ignore[arg-type]
    assert dispatcher.dispatch_once() == 0  # not claimable before its backoff elapses
    assert len(token_hashes(registration_id)) == 1  # kept: the email may still arrive


def test_a_sender_that_raises_is_a_temporary_failure(
    sessions: Sessions, json_logs: LogReader
) -> None:
    """Security review F8: an exception from the sender (a bug, or an unexpected OS error) is
    retried with backoff like a temporary failure. The loop keeps running, the link already
    created stays valid, and only the exception's type is logged, never its message."""
    registration_id, event_id = new_registration("raises@example.com")

    def explode(_email: object, _deadline: object) -> None:
        raise RuntimeError("sentinel-sender-detail raises@example.com")

    sender = ScriptedSender(on_send=explode)
    dispatcher = make_dispatcher(sessions, sender)

    assert dispatcher.dispatch_once() == 1  # claimed and handled: no exception escapes

    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["last_error"]) == ("pending", 1, "temporary")
    assert not state["leased"]
    low, high = BACKOFF_S[0] * 0.8, BACKOFF_S[0] * 1.2
    assert low - 1 <= float(state["due_in_s"]) <= high  # type: ignore[arg-type]
    assert len(token_hashes(registration_id)) == 1  # the link may already exist: kept
    logs = json_logs()
    [error] = [line for line in logs if line.get("event") == "outbox_sender_error"]
    assert error["error_type"] == "RuntimeError"
    rendered = repr(logs)
    assert "sentinel-sender-detail" not in rendered
    assert "raises@example.com" not in rendered


def test_backoff_schedule_and_jitter() -> None:
    assert BACKOFF_S == (30.0, 120.0, 600.0, 1800.0, 7200.0)
    assert sum(BACKOFF_S) == 9750.0  # 2 h 42.5 min between attempts 1 and 6: well within 24 h
    for attempts, base in enumerate(BACKOFF_S, start=1):
        for _ in range(50):
            assert base * 0.8 <= backoff_delay(attempts) <= base * 1.2


def test_the_sixth_attempt_is_the_last(sessions: Sessions) -> None:
    _, event_id = new_registration()
    sql("UPDATE email_outbox SET attempts = :a", a=OUTBOX_MAX_ATTEMPTS - 1)
    sender = ScriptedSender([SendResult(SendOutcome.TEMPORARY, OutboxError.CONNECTION)])
    dispatcher = make_dispatcher(sessions, sender)
    dispatcher.dispatch_once()
    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["last_error"]) == (
        "failed", OUTBOX_MAX_ATTEMPTS, "connection",
    )  # fmt: skip


def test_events_at_the_attempt_limit_are_never_claimed(sessions: Sessions) -> None:
    new_registration()
    sql("UPDATE email_outbox SET attempts = :a", a=OUTBOX_MAX_ATTEMPTS)
    assert make_dispatcher(sessions, ScriptedSender()).dispatch_once() == 0
    sql(
        "UPDATE email_outbox SET status = 'sending', lease_token = gen_random_uuid(), "
        "lease_expires_at = now() - interval '1 second'"
    )
    assert make_dispatcher(sessions, ScriptedSender()).dispatch_once() == 0  # nor reclaimed


def test_an_expired_registration_is_cancelled_without_a_token(sessions: Sessions) -> None:
    registration_id, event_id = new_registration()
    sql(
        "UPDATE pending_registrations SET created_at = now() - interval '8 days', "
        "expires_at = now() - interval '1 day'"
    )
    sender = ScriptedSender()
    make_dispatcher(sessions, sender).dispatch_once()
    assert sender.calls == []
    state = event_state(event_id)
    assert (state["status"], state["last_error"]) == ("cancelled", "ineligible")
    assert token_hashes(registration_id) == []


# ── Replacement and siblings ──────────────────────────────────


def test_tokens_are_replaced_only_by_a_newer_accepted_email(sessions: Sessions) -> None:
    registration_id, first = new_registration()
    sender = ScriptedSender()
    dispatcher = make_dispatcher(sessions, sender)
    dispatcher.dispatch_once()
    t1 = sha256(token_in(sender.calls[0][0]))

    def new_event() -> uuid.UUID:
        event_id = uuid.uuid4()
        sql(
            "INSERT INTO email_outbox (id, kind, registration_id) "
            "VALUES (:id, 'verify_registration', :r)",
            id=event_id,
            r=registration_id,
        )
        return event_id

    # A replacement that fails permanently: the first link stays valid.
    new_event()
    sender.results.append(SendResult(SendOutcome.PERMANENT, OutboxError.PERMANENT))
    dispatcher.dispatch_once()
    assert t1 in token_hashes(registration_id)

    # A replacement in flight: still valid during the send; deleted once it is accepted.
    third = new_event()
    seen_during_send: list[list[bytes]] = []
    sender.on_send = lambda *_: seen_during_send.append(token_hashes(registration_id))
    dispatcher.dispatch_once()
    assert t1 in seen_during_send[0]
    t3 = sha256(token_in(sender.calls[-1][0]))
    assert token_hashes(registration_id) == [t3]
    assert event_state(third)["status"] == "sent"
    assert event_state(first)["status"] == "sent"


def test_a_stale_lease_cannot_write_and_siblings_stay_valid(sessions: Sessions) -> None:
    """Dispatcher A is slow; its lease expires and B reclaims, sends a sibling and finishes.
    A's own finish then changes nothing (``lease_lost``)."""
    registration_id, event_id = new_registration()
    sender_b = ScriptedSender()
    dispatcher_b = make_dispatcher(sessions, sender_b)

    def a_is_slow(*_: object) -> None:
        shrink_lease(event_id, -1)  # A's lease has expired (as if A were paused)
        assert dispatcher_b.dispatch_once() == 1

    sender_a = ScriptedSender([SendResult(SendOutcome.UNKNOWN, OutboxError.UNKNOWN)], a_is_slow)
    make_dispatcher(sessions, sender_a).dispatch_once()

    state = event_state(event_id)
    assert (state["status"], state["attempts"]) == ("sent", 2)  # B's result, not A's "unknown"
    a_token, b_token = token_in(sender_a.calls[0][0]), token_in(sender_b.calls[0][0])
    assert sorted(token_hashes(registration_id)) == sorted([sha256(a_token), sha256(b_token)])


def test_a_crash_after_acceptance_causes_a_duplicate_with_a_working_link(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    registration_id, event_id = new_registration()

    class Crash(BaseException):
        pass

    def crash(*_: object) -> None:
        raise Crash

    first = ScriptedSender()
    crashing = make_dispatcher(sessions, first)
    monkeypatch.setattr(crashing, "_finish", crash)
    claimed = claim_now(sessions, lease_s=120)
    with pytest.raises(Crash):
        crashing.process(claimed)  # accepted by SMTP, never recorded
    assert event_state(event_id)["status"] == "sending"

    shrink_lease(event_id, -1)  # the lease runs out
    second = ScriptedSender()
    make_dispatcher(sessions, second).dispatch_once()

    assert event_state(event_id)["status"] == "sent"
    assert event_state(event_id)["attempts"] == 2
    first_token, second_token = token_in(first.calls[0][0]), token_in(second.calls[0][0])
    assert first_token != second_token  # a duplicate email, with its own link
    assert sorted(token_hashes(registration_id)) == sorted(
        [sha256(first_token), sha256(second_token)]
    )


# ── Insufficient budget (R1-R4) ───────────────────────────────


def test_r1_insufficient_budget_at_check_a_creates_no_token(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    registration_id, event_id = new_registration()
    original = repository.claim_one

    def claim_then_shrink(session: Session, **kwargs: Any) -> repository.Claim | None:
        claimed = original(session, **kwargs)
        if claimed is not None:  # only 5 s of lease left (margin 30 s): no budget
            session.execute(
                text(
                    "UPDATE email_outbox SET lease_expires_at = clock_timestamp() + "
                    "interval '5 seconds' WHERE id = :id"
                ),
                {"id": claimed.event_id},
            )
        return claimed

    monkeypatch.setattr(repository, "claim_one", claim_then_shrink)
    sender = ScriptedSender()
    dispatcher = make_dispatcher(sessions, sender)
    dispatcher.dispatch_once()

    assert sender.calls == []
    assert token_hashes(registration_id) == []
    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["last_error"]) == (
        "pending", 1, "insufficient_budget",
    )  # fmt: skip
    assert BACKOFF_S[0] * 0.8 - 1 <= float(state["due_in_s"]) <= BACKOFF_S[0] * 1.2  # type: ignore[arg-type]
    # R2: an immediate second pass claims nothing.
    assert dispatcher.dispatch_once() == 0

    # R3: insufficient at every attempt ends after exactly 6 claims, with no email sent.
    for _ in range(OUTBOX_MAX_ATTEMPTS + 2):
        sql("UPDATE email_outbox SET next_attempt_at = now() WHERE status = 'pending'")
        dispatcher.dispatch_once()
    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["last_error"]) == (
        "failed", OUTBOX_MAX_ATTEMPTS, "insufficient_budget",
    )  # fmt: skip
    assert sender.calls == []
    assert token_hashes(registration_id) == []


def test_r4_insufficient_budget_at_check_b_leaves_an_unsent_token(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    registration_id, event_id = new_registration()
    between_checks(monkeypatch, lambda: shrink_lease(event_id, 5))
    sender = ScriptedSender()
    make_dispatcher(sessions, sender).dispatch_once()

    assert sender.calls == []
    assert len(token_hashes(registration_id)) == 1  # created at A; never sent; expires unused
    state = event_state(event_id)
    assert (state["status"], state["last_error"]) == ("pending", "insufficient_budget")


def test_r6_one_attempt_limit_everywhere(sessions: Sessions) -> None:
    assert OUTBOX_MAX_ATTEMPTS == 6
    assert repository.CLAIM_SQL.compile().params["max_attempts"] == OUTBOX_MAX_ATTEMPTS
    migration = next(
        Path(__file__).parents[1].glob("migrations/versions/*_073ba82d3828_*.py")
    ).read_text()
    assert f"attempts BETWEEN 0 AND {OUTBOX_MAX_ATTEMPTS}" in migration
    assert "'insufficient_budget'" in migration
    (definition,) = sql(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
        "WHERE conname = 'ck_email_outbox_last_error_valid'"
    )[0]
    assert "insufficient_budget" in definition


# ── Deadline handed to the sender is exactly check B's (implementation check 2) ──


def test_the_sender_gets_exactly_the_deadline_validated_by_check_b(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    new_registration()
    locks = record_locks(monkeypatch)
    sender = ScriptedSender()
    make_dispatcher(sessions, sender).dispatch_once()

    assert len(locks) == 2  # check A, then check B
    check_b = locks[1]
    assert check_b is not None
    [(_email, deadline)] = sender.calls
    expected = compute_send_deadline(
        event_id=deadline.event_id,
        lease_token=deadline.lease_token,
        lease_expires_at=check_b.lease_expires_at,
        db_now=check_b.db_now,
        m0=check_b.m0,
        m1=check_b.m1,
        wall_at_m1=check_b.wall_at_m1,
        timing=make_dispatcher(sessions, sender).timing,
    )
    assert deadline == expected  # identical values, not recomputed after check B
    assert (deadline.m0, deadline.m1) != (locks[0].m0, locks[0].m1)  # type: ignore[union-attr]


# ── Lock-wait timing (L1-L6), short settings: lease 6 s, margin 2 s ──


def test_l1_waiting_for_the_event_lock_before_check_a_keeps_the_deadline_conservative(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, event_id = new_registration()
    locks = record_locks(monkeypatch)
    measured: list[tuple[float, float, float]] = []
    sender = ScriptedSender(on_send=lambda *_: measured.append(lease_bound(event_id)))
    dispatcher = make_dispatcher(sessions, sender, SHORT_TIMING)
    claimed = claim_now(sessions, SHORT_TIMING.lease_s)

    hold_row("email_outbox", event_id, 1.0)
    started = time.monotonic()
    dispatcher.process(claimed)

    check_a = locks[0]
    assert check_a is not None
    assert check_a.m0 - started >= 0.9  # check A waited for the lock before reading the clock
    [bound] = measured
    deadline_a = compute_send_deadline(
        event_id=event_id,
        lease_token=claimed.lease_token,
        lease_expires_at=check_a.lease_expires_at,
        db_now=check_a.db_now,
        m0=check_a.m0,
        m1=check_a.m1,
        wall_at_m1=check_a.wall_at_m1,
        timing=SHORT_TIMING,
    )
    assert_conservative(deadline_a.monotonic_s, check_a, bound, SHORT_TIMING.margin_s)
    check_b = locks[1]
    assert check_b is not None
    assert_conservative(sender.calls[0][1].monotonic_s, check_b, bound, SHORT_TIMING.margin_s)


def test_l2_a_long_lock_wait_before_check_a_releases_for_lack_of_budget(
    sessions: Sessions,
) -> None:
    registration_id, event_id = new_registration()
    sender = ScriptedSender()
    dispatcher = make_dispatcher(sessions, sender, SHORT_TIMING)
    claimed = claim_now(sessions, SHORT_TIMING.lease_s)

    hold_row("email_outbox", event_id, 4.0)  # about 2 s of the 6 s lease left afterwards
    dispatcher.process(claimed)

    assert sender.calls == []
    assert token_hashes(registration_id) == []
    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["last_error"]) == (
        "pending", 1, "insufficient_budget",
    )  # fmt: skip


@pytest.mark.parametrize("wait_s", [1.0, 4.0])
def test_l3_waiting_for_the_registration_lock_before_check_b(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch, wait_s: float
) -> None:
    registration_id, event_id = new_registration()
    locks = record_locks(monkeypatch)
    measured: list[tuple[float, float, float]] = []
    sender = ScriptedSender(on_send=lambda *_: measured.append(lease_bound(event_id)))
    dispatcher = make_dispatcher(sessions, sender, SHORT_TIMING)
    claimed = claim_now(sessions, SHORT_TIMING.lease_s)

    # As an API resend would: hold the registration row between check A and check B.
    def hold_registration() -> None:
        hold_row("pending_registrations", registration_id, wait_s)

    between_checks(monkeypatch, hold_registration)

    dispatcher.process(claimed)

    if wait_s < 2:
        check_b = locks[1]
        assert check_b is not None
        assert check_b.m0 - locks[0].m1 >= wait_s - 0.1  # type: ignore[union-attr]
        [bound] = measured
        assert_conservative(sender.calls[0][1].monotonic_s, check_b, bound, SHORT_TIMING.margin_s)
    else:
        assert sender.calls == []
        state = event_state(event_id)
        assert (state["status"], state["last_error"]) == ("pending", "insufficient_budget")


def test_l4_locks_first_then_a_separate_non_locking_clock_read(
    sessions: Sessions,
) -> None:
    new_registration()
    statements: list[str] = []

    def capture(_conn: Connection, _cursor: Any, statement: str, *_: Any) -> None:
        statements.append(" ".join(statement.split()))

    engine = engine_of(sessions)
    event.listen(engine, "before_cursor_execute", capture)
    try:
        make_dispatcher(sessions, ScriptedSender()).dispatch_once()
    finally:
        event.remove(engine, "before_cursor_execute", capture)

    def kind(statement: str) -> str:
        if statement.startswith("UPDATE email_outbox SET status = 'sending'"):
            return "claim"
        if "FOR UPDATE" in statement and "FROM pending_registrations" in statement:
            return "lock_registration"
        if "FOR UPDATE" in statement and "FROM email_outbox" in statement:
            return "lock_event"
        if statement.startswith("SELECT clock_timestamp()"):
            return "clock"
        return "other"

    kinds = [kind(s) for s in statements if not s.startswith(("BEGIN", "COMMIT", "ROLLBACK"))]
    sequence = [k for k in kinds if k != "other"]
    assert sequence == [
        "claim",
        "lock_registration", "lock_event", "clock",  # check A
        "lock_registration", "lock_event", "clock",  # check B
        "lock_registration", "lock_event",  # finish: no clock read
    ]  # fmt: skip
    for statement in statements:
        if "FOR UPDATE" in statement and "SKIP LOCKED" not in statement:
            assert "clock_timestamp" not in statement, statement


def test_l5_a_lease_that_changed_hands_during_the_wait_stops_everything(
    sessions: Sessions,
) -> None:
    registration_id, event_id = new_registration()
    sender = ScriptedSender()
    dispatcher = make_dispatcher(sessions, sender, SHORT_TIMING)
    claimed = claim_now(sessions, SHORT_TIMING.lease_s)
    held = threading.Event()

    def other_dispatcher_reclaims() -> None:
        engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
        try:
            with engine.begin() as connection:
                connection.execute(
                    text("SELECT 1 FROM email_outbox WHERE id = :id FOR UPDATE"), {"id": event_id}
                )
                held.set()
                time.sleep(1.0)
                connection.execute(
                    text(
                        "UPDATE email_outbox SET lease_token = gen_random_uuid(), "
                        "attempts = attempts + 1 WHERE id = :id"
                    ),
                    {"id": event_id},
                )
        finally:
            engine.dispose()

    threading.Thread(target=other_dispatcher_reclaims, daemon=True).start()
    assert held.wait(5)
    dispatcher.process(claimed)

    assert sender.calls == []
    assert token_hashes(registration_id) == []
    state = event_state(event_id)
    assert (state["status"], state["attempts"], state["leased"]) == ("sending", 2, True)


def test_l6_no_row_lock_is_held_while_sending(sessions: Sessions) -> None:
    registration_id, event_id = new_registration()
    locked: list[bool] = []

    def try_locks(*_: object) -> None:
        engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
        try:
            with engine.begin() as connection:
                connection.execute(
                    text("SELECT 1 FROM pending_registrations WHERE id = :id FOR UPDATE NOWAIT"),
                    {"id": registration_id},
                )
                connection.execute(
                    text("SELECT 1 FROM email_outbox WHERE id = :id FOR UPDATE NOWAIT"),
                    {"id": event_id},
                )
                locked.append(True)
        finally:
            engine.dispose()

    make_dispatcher(sessions, ScriptedSender(on_send=try_locks)).dispatch_once()
    assert locked == [True]
    pool = engine_of(sessions).pool
    assert isinstance(pool, QueuePool)
    assert pool.checkedout() == 0


def test_c2_the_clock_read_uses_clock_timestamp_not_transaction_time(
    sessions: Sessions,
) -> None:
    new_registration()
    claimed = claim_now(sessions, 120)
    with sessions.begin() as session:
        first = repository.lock_for_send(session, claimed)
        time.sleep(0.3)
        second = repository.lock_for_send(session, claimed)
        now_values = session.execute(text("SELECT now(), now()")).one()
    assert first is not None
    assert second is not None
    assert (second.db_now - first.db_now).total_seconds() >= 0.29  # advances within one txn
    assert now_values[0] == now_values[1]
    remaining_first = (first.lease_expires_at - first.db_now).total_seconds()
    remaining_second = (second.lease_expires_at - second.db_now).total_seconds()
    assert remaining_second < remaining_first  # R shrinks as real time passes


# ── Housekeeping ──────────────────────────────────────────────


def test_housekeeping_prunes_expired_registrations_but_keeps_their_events(
    sessions: Sessions,
) -> None:
    expired_id, expired_event = new_registration("expired@example.com")
    live_id, _live_event = new_registration("live@example.com")
    sql(
        "INSERT INTO email_verification_tokens (id, registration_id, outbox_event_id, email, "
        "token_hash, expires_at) VALUES (gen_random_uuid(), :r, :e, 'expired@example.com', "
        "sha256('x'::bytea), now() + interval '1 day')",
        r=expired_id,
        e=expired_event,
    )
    sql(
        "UPDATE pending_registrations SET created_at = now() - interval '8 days', "
        "expires_at = now() - interval '1 day' WHERE id = :r",
        r=expired_id,
    )

    report = make_dispatcher(sessions, ScriptedSender()).housekeeping()

    assert report.registrations_pruned == 1
    assert sql("SELECT id FROM pending_registrations") == [(live_id,)]
    state = event_state(expired_event)
    assert (state["status"], state["registration_id"], state["last_error"]) == (
        "cancelled", None, "ineligible",
    )  # fmt: skip
    assert token_hashes() == []


def test_housekeeping_skips_a_registration_that_is_in_use(sessions: Sessions) -> None:
    registration_id, _ = new_registration()
    sql(
        "UPDATE pending_registrations SET created_at = now() - interval '8 days', "
        "expires_at = now() - interval '1 day'"
    )
    hold_row("pending_registrations", registration_id, 1.0)
    report = make_dispatcher(sessions, ScriptedSender()).housekeeping()
    assert report.registrations_pruned == 0  # SKIP LOCKED: pruned on a later run
    time.sleep(1.1)
    assert make_dispatcher(sessions, ScriptedSender()).housekeeping().registrations_pruned == 1


def test_housekeeping_fails_exhausted_expired_leases(sessions: Sessions) -> None:
    _, event_id = new_registration()
    sql(
        "UPDATE email_outbox SET status = 'sending', attempts = :a, "
        "lease_token = gen_random_uuid(), lease_expires_at = now() - interval '1 second'",
        a=OUTBOX_MAX_ATTEMPTS,
    )
    assert make_dispatcher(sessions, ScriptedSender()).housekeeping().leases_failed == 1
    state = event_state(event_id)
    assert (state["status"], state["last_error"], state["leased"]) == (
        "failed", "lease_expired", False,
    )  # fmt: skip


def test_housekeeping_prunes_finished_events_after_30_days(sessions: Sessions) -> None:
    sql(
        "INSERT INTO email_outbox (id, kind, status, sent_at, finished_at, created_at) VALUES "
        "(gen_random_uuid(), 'verify_registration', 'sent', now(), now() - interval '31 days', "
        "now() - interval '31 days'), "
        "(gen_random_uuid(), 'verify_registration', 'failed', NULL, now() - interval '29 days', "
        "now() - interval '29 days')"
    )
    assert make_dispatcher(sessions, ScriptedSender()).housekeeping().events_pruned == 1
    assert sql("SELECT status FROM email_outbox") == [("failed",)]


# ── Concurrency ───────────────────────────────────────────────


def test_concurrent_dispatchers_send_each_event_exactly_once(sessions: Sessions) -> None:
    events = [new_registration(f"user{n}@example.com")[1] for n in range(12)]
    sender = ScriptedSender(on_send=lambda *_: time.sleep(0.05))
    dispatchers = [make_dispatcher(sessions, sender) for _ in range(3)]
    errors: list[BaseException] = []

    def drain(dispatcher: Any) -> None:
        try:
            while dispatcher.dispatch_once():
                pass
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=drain, args=(d,)) for d in dispatchers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert errors == []
    sent_to = sorted(email.rcpt_to for email, _ in sender.calls)
    assert sent_to == sorted(f"user{n}@example.com" for n in range(12))
    assert all(event_state(e)["status"] == "sent" for e in events)
    assert all(event_state(e)["attempts"] == 1 for e in events)


# ── With the real API: in-flight races and an end-to-end journey ──


async def run_in_thread(dispatcher: Any) -> asyncio.Task[int]:
    return asyncio.create_task(asyncio.to_thread(dispatcher.dispatch_once))


async def test_resend_during_an_in_flight_send_keeps_its_link_valid(
    auth_app: AuthApp, sessions: Sessions
) -> None:
    """The exact scenario from the design review: a resend arrives while the first email is
    being sent. It is merged, and the in-flight link works."""
    email = "racer@example.com"
    await register(auth_app.client, email)
    blocker = Blocker()
    sender = ScriptedSender(on_send=blocker)
    task = await run_in_thread(make_dispatcher(sessions, sender))
    assert await asyncio.to_thread(blocker.started.wait, 10)

    resend = await auth_app.client.post(
        "/api/v1/auth/resend-verification",
        json={"email": email},
        headers={"Origin": "http://localhost:3000"},
    )
    assert resend.status_code == 202
    in_flight = token_in(sender.calls[0][0])
    assert token_hashes() == [sha256(in_flight)]  # untouched
    assert sql("SELECT count(*) FROM email_outbox") == [(1,)]  # merged: no new event

    blocker.release.set()
    assert await task == 1
    assert (await verify(auth_app.client, in_flight)).status_code == 201


async def test_verification_during_a_send_cancels_the_event_and_the_late_finish_is_ignored(
    auth_app: AuthApp, sessions: Sessions
) -> None:
    email = "fast@example.com"
    await register(auth_app.client, email)
    blocker = Blocker()
    sender = ScriptedSender(on_send=blocker)
    task = await run_in_thread(make_dispatcher(sessions, sender))
    assert await asyncio.to_thread(blocker.started.wait, 10)

    # The user clicks a link they already have (here: the one being sent).
    assert (await verify(auth_app.client, token_in(sender.calls[0][0]))).status_code == 201
    blocker.release.set()
    await task

    assert sql("SELECT status, registration_id FROM email_outbox") == [("cancelled", None)]
    assert sql("SELECT count(*) FROM users") == [(1,)]


async def test_pruning_during_a_send_is_safe(auth_app: AuthApp, sessions: Sessions) -> None:
    await register(auth_app.client, "slow@example.com")
    blocker = Blocker()
    sender = ScriptedSender(on_send=blocker)
    dispatcher = make_dispatcher(sessions, sender)
    task = await run_in_thread(dispatcher)
    assert await asyncio.to_thread(blocker.started.wait, 10)
    sql(
        "UPDATE pending_registrations SET created_at = now() - interval '8 days', "
        "expires_at = now() - interval '1 day'"
    )
    report = await asyncio.to_thread(make_dispatcher(sessions, ScriptedSender()).housekeeping)
    assert report.registrations_pruned == 1  # no lock was held during the send
    blocker.release.set()
    await task
    assert sql("SELECT status, last_error FROM email_outbox") == [("cancelled", "ineligible")]
    assert token_hashes() == []


async def test_end_to_end_register_dispatch_verify_login(
    auth_app: AuthApp, sessions: Sessions
) -> None:
    """The backend journey with a test double instead of Mailpit (gate U3): register through
    the API, the dispatcher sends, the link is taken from the message, verified, then login."""
    email = "journey@example.com"
    assert (await register(auth_app.client, email)).status_code == 202
    sender = ScriptedSender()
    assert await asyncio.to_thread(make_dispatcher(sessions, sender).dispatch_once) == 1
    [(message, _deadline)] = sender.calls
    assert message.rcpt_to == email
    assert "http://localhost:3000/verify-email#token=" in message.message
    assert (await verify(auth_app.client, token_in(message))).status_code == 201
    response = await login(auth_app.client, email)
    assert response.status_code == 200
    assert response.json()["user"]["email"] == email


def test_the_lock_wait_check_detects_a_clock_read_taken_before_the_lock(
    sessions: Sessions,
) -> None:
    """Sensitivity check for L1/L3: the bug they guard against (reading the database clock, then
    waiting for the row lock, then recording local time) must fail ``assert_conservative``."""
    _, event_id = new_registration()
    claimed = claim_now(sessions, SHORT_TIMING.lease_s)
    hold_row("email_outbox", event_id, 1.0)
    with sessions.begin() as session:
        clock = session.execute(
            repository.CLOCK_SQL,
            {"event_id": claimed.event_id, "lease_token": claimed.lease_token},
        ).one()  # read first (the bug) ...
        assert repository.lock_rows(session, claimed) is not None  # ... then wait ~1 s
        m0 = time.monotonic()  # ... then record local time
        buggy = repository.LockedForSend(
            email=EMAIL,
            registration_expired=False,
            db_now=clock.db_now,
            lease_expires_at=clock.lease_expires_at,
            m0=m0,
            m1=time.monotonic(),
            wall_at_m1=time.time(),
        )
    deadline = compute_send_deadline(
        event_id=event_id,
        lease_token=claimed.lease_token,
        lease_expires_at=buggy.lease_expires_at,
        db_now=buggy.db_now,
        m0=buggy.m0,
        m1=buggy.m1,
        wall_at_m1=buggy.wall_at_m1,
        timing=SHORT_TIMING,
    )
    with pytest.raises(AssertionError):
        assert_conservative(
            deadline.monotonic_s, buggy, lease_bound(event_id), SHORT_TIMING.margin_s
        )


async def test_end_to_end_through_the_real_smtp_child(
    auth_app: AuthApp, sessions: Sessions
) -> None:
    """Register → dispatcher → production SMTP child → scripted SMTP server → link → verify →
    login. A substitute for the Mailpit journey (blocked by gate U3), not equivalent to it."""
    from tests.support.fake_smtp import FakeSmtpServer
    from visioniq.modules.notifications.email import SmtpSender, SmtpTransport

    email = "smtp-journey@example.com"
    assert (await register(auth_app.client, email)).status_code == 202
    with FakeSmtpServer() as server:
        sender = SmtpSender(
            SmtpTransport(host="127.0.0.1", port=server.port, security="none"),
            timing=SHORT_TIMING,
        )
        dispatcher = dispatcher_module.Dispatcher(
            sessions=sessions,
            sender=sender,
            public_app_url="http://localhost:3000",
            email_from="VisionIQ <no-reply@visioniq.example.com>",
            timing=SHORT_TIMING,
        )
        assert await asyncio.to_thread(dispatcher.dispatch_once) == 1
        [delivered] = server.observed.messages
    assert sql("SELECT status FROM email_outbox") == [("sent",)]
    text_message = delivered.decode("ascii")
    assert f"To: {email}" in text_message
    token = text_message.split("#token=", 1)[1][:43]
    assert (await verify(auth_app.client, token)).status_code == 201
    assert (await login(auth_app.client, email)).status_code == 200
