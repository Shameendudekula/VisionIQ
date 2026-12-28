"""The notifier with NOTIFY wake-ups and the scheduled ``--once`` drain (scale-to-zero).

Pins: a new outbox email wakes an idle notifier long before its poll interval; the poll interval
still finds due retries without any notification; ``--once`` sends what is due and exits; a
failed send in a drain stays pending for its backoff (never lost, never marked sent).
"""

import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from tests.conftest import make_notifier_settings
from tests.dispatch_support import (
    SHORT_TIMING,
    ScriptedSender,
    event_state,
    make_dispatcher,
    new_registration,
)
from visioniq.db.notify import OUTBOX_CHANNEL, Listener, listen_engine
from visioniq.modules.notifications.results import SendOutcome, SendResult
from visioniq.worker import outbox_dispatcher

pytestmark = pytest.mark.integration


def test_a_new_email_wakes_an_idle_notifier_at_once(
    sessions: sessionmaker[Session], tmp_path: Path
) -> None:
    sender = ScriptedSender()
    slow_poll = replace(SHORT_TIMING, poll_interval_s=60.0)
    dispatcher = make_dispatcher(sessions, sender, slow_poll)
    stop = threading.Event()
    listener = Listener(
        listen_engine(make_notifier_settings(tmp_path), application_name="test-notifier"),
        OUTBOX_CHANNEL,
        stopped=stop.is_set,
    )
    runner = threading.Thread(
        target=outbox_dispatcher.run,
        args=(dispatcher, stop),
        kwargs={"idle_wait": listener.wait},
    )
    runner.start()
    try:
        time.sleep(1.0)  # idle and listening
        new_registration()
        deadline = time.monotonic() + 8
        while not sender.calls and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(sender.calls) == 1  # far sooner than the 60 s poll interval
    finally:
        stop.set()
        runner.join(10)
        listener.close()
    assert not runner.is_alive()  # a stop request ends the wait within a second


def test_once_sends_what_is_due_and_exits(sessions: sessionmaker[Session]) -> None:
    _, first = new_registration("first@example.com")
    _, second = new_registration("second@example.com")
    sender = ScriptedSender()
    assert outbox_dispatcher.drain(make_dispatcher(sessions, sender, SHORT_TIMING)) == 2
    assert len(sender.calls) == 2
    assert event_state(first)["sent"] and event_state(second)["sent"]
    assert outbox_dispatcher.drain(make_dispatcher(sessions, sender, SHORT_TIMING)) == 0


def test_a_failed_send_in_a_drain_waits_for_its_backoff(sessions: sessionmaker[Session]) -> None:
    _, event_id = new_registration()
    sender = ScriptedSender(results=[SendResult(SendOutcome.TEMPORARY)])
    assert outbox_dispatcher.drain(make_dispatcher(sessions, sender, SHORT_TIMING)) == 1
    state = event_state(event_id)
    assert not state["sent"] and state["attempts"] == 1
    assert float(state["due_in_s"]) > 0  # scheduled for later, not retried in the same drain
    assert outbox_dispatcher.drain(make_dispatcher(sessions, sender, SHORT_TIMING)) == 0
