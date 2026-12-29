"""The email outbox dispatcher (ADR-0010 §5-§7). Synchronous; run by the notifier process.

Per claimed event:

1. **Claim one event** (its own transaction; event locks only, ``SKIP LOCKED``): ``sending``, a
   new lease, ``attempts + 1``. One event per claim, so each lease starts when that event is about
   to be processed; with batches, a slow send would use up the leases of the events waiting behind
   it, and each would lose an attempt to an insufficient-budget release.
2. **Check A + token** (one transaction): lock registration then event, read the clock
   separately, compute the deadline; too little budget → release with backoff and create no
   token; otherwise insert a sibling token (hash only) and commit.
3. **Check B** (its own short transaction, committed before sending): the same check again. The
   resulting :class:`SendDeadline` is passed unchanged to the sender, so the child's deadline is
   exactly the one validated here.
4. **Send**, with no transaction open.
5. **Finish** (one transaction): lock registration then event; every write is fenced by the
   lease. Accepted → ``sent`` and delete the registration's older tokens; refused (5xx) →
   ``failed``; temporary or unknown → ``pending`` with backoff, or ``failed`` after the last
   attempt; lease lost → nothing changes.

Delivery is at-least-once: a crash after acceptance, or an unknown outcome, leads to another
attempt with another (sibling) token, so a duplicate email is possible and both links work.
"""

import secrets
from dataclasses import dataclass
from typing import Final, Protocol

from sqlalchemy.orm import Session, sessionmaker

from visioniq.core.logging import get_logger
from visioniq.core.security.opaque_tokens import generate_token
from visioniq.modules.identity import retention
from visioniq.modules.notifications import repository
from visioniq.modules.notifications.deadline import (
    DEFAULT_TIMING,
    DispatchTiming,
    SendDeadline,
    compute_send_deadline,
    has_sufficient_budget,
)
from visioniq.modules.notifications.email import (
    EmailSender,
    OutgoingEmail,
    compose_verification_email,
)
from visioniq.modules.notifications.health import Backlog
from visioniq.modules.notifications.models import OUTBOX_MAX_ATTEMPTS, OutboxError
from visioniq.modules.notifications.results import SendOutcome, SendResult

logger = get_logger(__name__)

# Delay before attempts 2-6 (P8): 30 s, 2 min, 10 min, 30 min, 2 h; about 2 h 43 min in total,
# well within the 24 h token lifetime. Each delay varies by ±20 %.
BACKOFF_S: Final = (30.0, 120.0, 600.0, 1800.0, 7200.0)
BACKOFF_JITTER: Final = 0.2
HOUSEKEEPING_BATCH: Final = 100

_random = secrets.SystemRandom()


def backoff_delay(attempts_made: int, *, jitter: float | None = None) -> float:
    """Seconds before the next attempt, after ``attempts_made`` attempts (1-5)."""
    base = BACKOFF_S[min(max(attempts_made, 1), len(BACKOFF_S)) - 1]
    factor = _random.uniform(1 - BACKOFF_JITTER, 1 + BACKOFF_JITTER) if jitter is None else jitter
    return base * factor


class _BatchStep(Protocol):
    def __call__(self, session: Session, *, batch: int) -> int: ...


@dataclass(frozen=True, slots=True)
class HousekeepingReport:
    registrations_pruned: int
    leases_failed: int
    events_pruned: int
    sessions_pruned: int


class Dispatcher:
    def __init__(
        self,
        *,
        sessions: sessionmaker[Session],
        sender: EmailSender,
        public_app_url: str,
        email_from: str,
        timing: DispatchTiming = DEFAULT_TIMING,
        cap: repository.DispatchCap | None = None,
    ) -> None:
        self._sessions = sessions
        self._sender = sender
        self._public_app_url = public_app_url
        self._email_from = email_from
        self._timing = timing
        self._cap = cap
        self._capped = False  # log the cap once per change, not on every poll

    @property
    def timing(self) -> DispatchTiming:
        return self._timing

    def backlog(self) -> Backlog:
        """The outbox counts the health check uses (security review F14)."""
        with self._sessions.begin() as session:
            return repository.backlog(session)

    # ── Dispatch ──────────────────────────────────────────────

    def dispatch_once(self) -> int:
        """Claim and process one due event. Returns 1 if one was claimed, else 0 (nothing due, or
        the deployment's send cap reached: due events then wait, and expire with their
        registration if the window does not free up in time)."""
        with self._sessions.begin() as session:
            claimed = repository.claim_one(session, lease_s=self._timing.lease_s, cap=self._cap)
        if isinstance(claimed, repository.DispatchCapReached):
            if not self._capped and self._cap is not None:
                logger.warning(
                    "outbox_dispatch_cap_reached",
                    limit=self._cap.limit,
                    window_s=self._cap.window_s,
                )
            self._capped = True
            return 0
        if self._capped:
            logger.info("outbox_dispatch_cap_cleared")
            self._capped = False
        if claimed is None:
            return 0
        logger.info("outbox_claimed", event_id=str(claimed.event_id), attempt=claimed.attempts)
        try:
            self.process(claimed)
        except Exception as exc:
            # The lease expires and the event is reclaimed; never crash the loop.
            logger.error(
                "outbox_event_error",
                event_id=str(claimed.event_id),
                error_type=type(exc).__name__,
            )
        return 1

    def process(self, claimed: repository.Claim) -> None:
        token = generate_token()
        # Check A, then the sibling token, in one transaction.
        with self._sessions.begin() as session:
            checked = self._check_budget(session, claimed, stage="A")
            if checked is None:
                return
            _deadline_a, email = checked
            from visioniq.modules.identity.models import PendingRegistration

            registration = session.get(PendingRegistration, claimed.registration_id)
            reset = registration is not None and registration.reset_user_id is not None
            repository.insert_token(
                session, claimed, email=email, token_hash=token.token_hash, reset=reset
            )
        message = compose_verification_email(
            reset=reset,
            to=email,
            token=token.value,
            public_app_url=self._public_app_url,
            email_from=self._email_from,
        )
        # Check B, committed (locks released) before anything is sent.
        with self._sessions.begin() as session:
            checked = self._check_budget(session, claimed, stage="B")
        if checked is None:
            return
        deadline, _email = checked  # exactly the values validated by check B go to the sender
        result = self._send(message, deadline, claimed)
        self._finish(claimed, result)

    def _check_budget(
        self, session: Session, claimed: repository.Claim, *, stage: str
    ) -> tuple[SendDeadline, str] | None:
        locked = repository.lock_for_send(session, claimed)
        if locked is None:
            self._log_lease_lost(claimed, stage=f"check_{stage.lower()}")
            return None
        if locked.registration_expired:
            if repository.cancel(session, claimed, OutboxError.INELIGIBLE):
                logger.info("outbox_cancelled", event_id=str(claimed.event_id), reason="expired")
            return None
        deadline = compute_send_deadline(
            event_id=claimed.event_id,
            lease_token=claimed.lease_token,
            lease_expires_at=locked.lease_expires_at,
            db_now=locked.db_now,
            m0=locked.m0,
            m1=locked.m1,
            wall_at_m1=locked.wall_at_m1,
            timing=self._timing,
        )
        if not has_sufficient_budget(deadline, self._timing):
            self._retry_or_fail(session, claimed, OutboxError.INSUFFICIENT_BUDGET)
            logger.warning(
                "outbox_released_budget",
                event_id=str(claimed.event_id),
                attempt=claimed.attempts,
                check=stage,
                budget_ms=round(deadline.budget_s * 1000),
            )
            return None
        return deadline, locked.email

    def _send(
        self, message: OutgoingEmail, deadline: SendDeadline, claimed: repository.Claim
    ) -> SendResult:
        try:
            return self._sender.send(message, deadline)
        except Exception as exc:
            logger.error(
                "outbox_sender_error", event_id=str(claimed.event_id), error_type=type(exc).__name__
            )
            return SendResult(SendOutcome.TEMPORARY, OutboxError.TEMPORARY)

    def _finish(self, claimed: repository.Claim, result: SendResult) -> None:
        with self._sessions.begin() as session:
            if repository.lock_rows(session, claimed) is None:
                self._log_lease_lost(claimed, stage="finish", outcome=result.outcome.value)
                return
            if result.outcome is SendOutcome.SENT:
                repository.mark_sent(session, claimed)
                logger.info("outbox_sent", event_id=str(claimed.event_id), attempt=claimed.attempts)
            elif result.outcome is SendOutcome.PERMANENT:
                repository.mark_failed(session, claimed, OutboxError.PERMANENT)
                self._log_failed(claimed, OutboxError.PERMANENT, result)
            else:
                self._retry_or_fail(session, claimed, result.error or OutboxError.TEMPORARY, result)

    def _retry_or_fail(
        self,
        session: Session,
        claimed: repository.Claim,
        error: OutboxError,
        result: SendResult | None = None,
    ) -> None:
        if claimed.attempts >= OUTBOX_MAX_ATTEMPTS:
            repository.mark_failed(session, claimed, error)
            self._log_failed(claimed, error, result)
            return
        delay = backoff_delay(claimed.attempts)
        repository.release_for_retry(session, claimed, error, delay)
        logger.info(
            "outbox_retry",
            event_id=str(claimed.event_id),
            attempt=claimed.attempts,
            error=error.value,
            stage=result.stage if result else None,
            delay_s=round(delay),
        )

    @staticmethod
    def _log_failed(
        claimed: repository.Claim, error: OutboxError, result: SendResult | None
    ) -> None:
        logger.warning(
            "outbox_failed",
            event_id=str(claimed.event_id),
            attempt=claimed.attempts,
            error=error.value,
            stage=result.stage if result else None,
        )

    @staticmethod
    def _log_lease_lost(
        claimed: repository.Claim, *, stage: str, outcome: str | None = None
    ) -> None:
        logger.warning(
            "lease_lost",
            event_id=str(claimed.event_id),
            attempt=claimed.attempts,
            stage=stage,
            outcome=outcome,
        )

    # ── Housekeeping (hourly) ─────────────────────────────────

    def housekeeping(self, *, batch: int = HOUSEKEEPING_BATCH) -> HousekeepingReport:
        registrations = self._repeat(repository.prune_expired_registrations, batch)
        with self._sessions.begin() as session:
            leases = repository.fail_exhausted_leases(session)
        events = self._repeat(repository.prune_finished_events, batch)
        # Identity retention runs here too: this is the platform's one periodic housekeeping.
        sessions = self._repeat(retention.prune_sessions, batch)
        report = HousekeepingReport(registrations, leases, events, sessions)
        logger.info(
            "housekeeping_pruned",
            registrations=registrations,
            exhausted_leases=leases,
            events=events,
            sessions=sessions,
        )
        return report

    def _repeat(self, step: _BatchStep, batch: int) -> int:
        total = 0
        while True:
            with self._sessions.begin() as session:
                done = step(session, batch=batch)
            total += done
            if done < batch:
                return total
