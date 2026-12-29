"""The deployment-wide SMTP attempt cap (``VISIONIQ_EMAIL_DISPATCH_LIMIT``) against PostgreSQL.

The request limits in the API count requests; each email can take up to six attempts. This cap
counts the notifier's claims (every one may reach SMTP, retries and reclaims included) and is
atomic across notifier processes.
"""

import threading
import time
import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session, sessionmaker

from tests.auth_support import sql
from tests.conftest import LogReader
from tests.dispatch_support import ScriptedSender, event_state, new_registration
from tests.test_process_settings import NOTIFIER_ENV, use
from visioniq.core.config import NotifierSettings
from visioniq.modules.notifications import repository
from visioniq.modules.notifications.dispatcher import Dispatcher
from visioniq.modules.notifications.models import OutboxError
from visioniq.modules.notifications.results import SendOutcome, SendResult
from visioniq.worker.outbox_dispatcher import dispatch_cap

pytestmark = pytest.mark.integration

Sessions = sessionmaker[Session]
TEMPORARY = SendResult(SendOutcome.TEMPORARY, OutboxError.TEMPORARY)


def capped(sessions: Sessions, sender: ScriptedSender, limit: int, window_s: int = 86_400) -> Any:
    return Dispatcher(
        sessions=sessions,
        sender=sender,
        public_app_url="http://localhost:3000",
        email_from="VisionIQ <no-reply@visioniq.example.com>",
        cap=repository.DispatchCap(limit, window_s),
    )


def make_due(event_id: uuid.UUID) -> None:
    sql("UPDATE email_outbox SET next_attempt_at = clock_timestamp() WHERE id = :id", id=event_id)


def test_retries_count_against_the_cap(sessions: Sessions, json_logs: LogReader) -> None:
    _registration, event_id = new_registration("retry@example.com")
    sender = ScriptedSender(results=[TEMPORARY, TEMPORARY, TEMPORARY])
    dispatcher = capped(sessions, sender, limit=2)

    assert dispatcher.dispatch_once() == 1
    make_due(event_id)
    assert dispatcher.dispatch_once() == 1
    make_due(event_id)
    # Both slots went to one email's attempts: the third attempt waits.
    assert dispatcher.dispatch_once() == 0
    assert dispatcher.dispatch_once() == 0
    assert len(sender.calls) == 2
    state = event_state(event_id)
    assert (state["status"], state["attempts"]) == ("pending", 2)
    # Logged once when the cap is reached, not on every poll; the address is never logged.
    reached = [line for line in json_logs() if line.get("event") == "outbox_dispatch_cap_reached"]
    assert len(reached) == 1
    assert (reached[0]["limit"], reached[0]["window_s"]) == (2, 86_400)
    assert "retry@example.com" not in repr(json_logs())


def test_the_cap_holds_across_concurrent_notifiers(sessions: Sessions) -> None:
    events = [new_registration(f"user{n}@example.com")[1] for n in range(12)]
    sender = ScriptedSender(on_send=lambda *_: time.sleep(0.02))
    dispatchers = [capped(sessions, sender, limit=5) for _ in range(4)]
    errors: list[BaseException] = []

    def drain(dispatcher: Any) -> None:
        try:
            for _ in range(10):  # keep trying after refusals: none may slip through
                dispatcher.dispatch_once()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=drain, args=(d,)) for d in dispatchers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert errors == []
    assert len(sender.calls) == 5
    states = [event_state(e) for e in events]
    assert sum(s["status"] == "sent" for s in states) == 5
    assert all(s["attempts"] == 0 for s in states if s["status"] == "pending")


def test_attempts_finished_before_the_window_are_not_counted(sessions: Sessions) -> None:
    _r, old = new_registration("old@example.com")
    sender = ScriptedSender()
    assert capped(sessions, sender, limit=1, window_s=3600).dispatch_once() == 1
    assert event_state(old)["status"] == "sent"

    _r, new = new_registration("new@example.com")
    dispatcher = capped(sessions, sender, limit=1, window_s=3600)
    assert dispatcher.dispatch_once() == 0  # the sent email is within the hour
    sql(
        "UPDATE email_outbox SET finished_at = clock_timestamp() - interval '2 hours', "
        "sent_at = clock_timestamp() - interval '2 hours' WHERE id = :id",
        id=old,
    )
    assert dispatcher.dispatch_once() == 1  # out of the window: the slot is free again
    assert event_state(new)["status"] == "sent"
    assert len(sender.calls) == 2


def test_active_events_count_with_every_attempt_so_far(sessions: Sessions) -> None:
    _r, event_id = new_registration("active@example.com")
    sql("UPDATE email_outbox SET attempts = 3 WHERE id = :id", id=event_id)
    with sessions.begin() as session:
        assert repository.recent_attempts(session, window_s=60) == 3


def test_without_a_cap_nothing_is_counted_or_refused(sessions: Sessions) -> None:
    events = [new_registration(f"free{n}@example.com")[1] for n in range(3)]
    sender = ScriptedSender()
    dispatcher = Dispatcher(
        sessions=sessions,
        sender=sender,
        public_app_url="http://localhost:3000",
        email_from="VisionIQ <no-reply@visioniq.example.com>",
    )
    while dispatcher.dispatch_once():
        pass
    assert all(event_state(e)["status"] == "sent" for e in events)


def test_the_notifier_reads_the_cap_from_its_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, NOTIFIER_ENV)
    monkeypatch.delenv("VISIONIQ_EMAIL_DISPATCH_LIMIT", raising=False)
    assert dispatch_cap(NotifierSettings(_env_file=None)) is None
    monkeypatch.setenv("VISIONIQ_EMAIL_DISPATCH_LIMIT", "150/86400")
    assert dispatch_cap(NotifierSettings(_env_file=None)) == repository.DispatchCap(150, 86_400)
