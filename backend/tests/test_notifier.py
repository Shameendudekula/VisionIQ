"""Email composition, the development file sender, sender selection and the notifier runner."""

import stat
import threading
import time
import uuid
from datetime import UTC, datetime
from email import message_from_string, policy
from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from tests.conftest import UNREACHABLE_DATABASE_URL, make_notifier_settings, make_settings
from tests.dispatch_support import ScriptedSender, make_dispatcher, new_registration
from visioniq.core.config import Environment
from visioniq.modules.notifications.deadline import DEFAULT_TIMING, SendDeadline
from visioniq.modules.notifications.email import (
    VERIFICATION_SUBJECT,
    FileSender,
    MemorySender,
    SmtpSender,
    compose_verification_email,
    create_sender,
    sender_address,
)
from visioniq.modules.notifications.health import HeartbeatWriter
from visioniq.modules.notifications.results import SendOutcome
from visioniq.worker import outbox_dispatcher

TOKEN = "T" * 43


def deadline() -> SendDeadline:
    now = datetime.now(UTC)
    return SendDeadline(uuid.uuid4(), uuid.uuid4(), now, now, 0.0, 0.0, 60.0, time.time() + 60)


def compose(public_app_url: str = "https://app.example.com") -> str:
    return compose_verification_email(
        to="someone@example.com",
        token=TOKEN,
        public_app_url=public_app_url,
        email_from="VisionIQ <no-reply@visioniq.example.com>",
    ).message


def test_the_verification_email_is_plain_ascii_text_with_one_configured_link() -> None:
    raw = compose()
    parsed = message_from_string(raw, policy=policy.default)
    assert raw.isascii()
    assert "\r\n" in raw
    assert parsed["Subject"] == VERIFICATION_SUBJECT
    assert parsed["To"] == "someone@example.com"
    assert parsed["From"] == "VisionIQ <no-reply@visioniq.example.com>"
    assert parsed["Auto-Submitted"] == "auto-generated"
    assert parsed["Message-ID"].endswith("@visioniq.example.com>")
    assert parsed.get_content_type() == "text/plain"  # P11: no HTML part
    assert not parsed.is_multipart()
    assert parsed["Content-Transfer-Encoding"] == "7bit"
    body = parsed.get_content()
    assert body.count("https://") == 1
    assert f"https://app.example.com/verify-email#token={TOKEN}" in body
    assert "24 hours" in body


def test_the_link_comes_only_from_configuration() -> None:
    assert f"http://localhost:3000/verify-email#token={TOKEN}" in compose("http://localhost:3000")


@pytest.mark.parametrize(
    "value", ["", "no address", "VisionIQ <bad\r\nBcc: x@example.com>", "ü <ü@example.com>"]
)
def test_email_from_must_hold_a_safe_address(value: str) -> None:
    with pytest.raises(ValueError, match="VISIONIQ_EMAIL_FROM"):
        sender_address(value)


def test_file_sender_writes_owner_only_files(tmp_path: Path) -> None:
    directory = tmp_path / "mail"
    email = compose_verification_email(
        to="a@example.com",
        token=TOKEN,
        public_app_url="http://localhost:3000",
        email_from="VisionIQ <no-reply@visioniq.example.com>",
    )
    result = FileSender(directory).send(email, deadline())
    assert result.outcome is SendOutcome.SENT
    [path] = list(directory.iterdir())
    assert path.suffix == ".eml"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert path.read_bytes() == email.message.encode("ascii")  # CRLF preserved


def test_sender_selection_follows_settings(tmp_path: Path) -> None:
    development = make_settings(tmp_path, environment=Environment.DEVELOPMENT)
    assert isinstance(create_sender(development, timing=DEFAULT_TIMING), FileSender)
    smtp = make_settings(tmp_path, email_backend="smtp", smtp_host="localhost", smtp_port=1025)
    assert isinstance(create_sender(smtp, timing=DEFAULT_TIMING), SmtpSender)
    memory = make_settings(tmp_path, email_backend="memory")
    assert isinstance(create_sender(memory, timing=DEFAULT_TIMING), MemorySender)


def test_smtp_credentials_never_appear_in_the_senders_repr(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path, email_backend="smtp", smtp_host="smtp.example.com", smtp_password="pw-sentinel"
    )
    sender = create_sender(settings, timing=DEFAULT_TIMING)
    assert isinstance(sender, SmtpSender)
    assert "pw-sentinel" not in repr(sender._transport)


# ── Runner ────────────────────────────────────────────────────


def test_the_notifier_refuses_the_memory_backend(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="memory"):
        outbox_dispatcher.build_dispatcher(make_notifier_settings(tmp_path, email_backend="memory"))


def test_the_health_check_needs_a_live_heartbeat_and_the_database(
    tmp_path: Path, migrated_database_url: str
) -> None:
    """Security review F14: database connectivity alone is not health. Without a heartbeat from
    a running loop the check fails; with one, it passes only if the database answers too."""
    settings = make_notifier_settings(tmp_path)
    assert outbox_dispatcher.check(settings) == 1  # no notifier has run here
    writer = HeartbeatWriter(settings.notifier_heartbeat_file)
    writer.start()
    writer.success()
    assert outbox_dispatcher.check(settings) == 0
    unreachable = make_notifier_settings(
        tmp_path, database_url=UNREACHABLE_DATABASE_URL, database_connect_timeout_s=1
    )
    assert outbox_dispatcher.check(unreachable) == 1


@pytest.mark.integration
def test_the_run_loop_sends_and_stops_when_asked(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    new_registration()
    sender = ScriptedSender()
    dispatcher = make_dispatcher(sessions, sender)
    stop = threading.Event()
    housekeeping_runs: list[int] = []
    original = dispatcher.housekeeping

    def counting_housekeeping() -> object:
        housekeeping_runs.append(1)
        return original()

    monkeypatch.setattr(dispatcher, "housekeeping", counting_housekeeping)
    runner = threading.Thread(target=outbox_dispatcher.run, args=(dispatcher, stop))
    runner.start()
    deadline_at = time.monotonic() + 10
    while not sender.calls and time.monotonic() < deadline_at:
        time.sleep(0.05)
    stop.set()
    runner.join(10)
    assert not runner.is_alive()
    assert len(sender.calls) == 1
    assert housekeeping_runs == [1]  # once at start, then hourly


def _notifier_env(tmp_path: Path) -> dict[str, str]:
    import os

    from tests.conftest import TEST_DATABASE_URL

    return {
        "PGOPTIONS": os.environ.get("PGOPTIONS", ""),
        "PATH": os.environ.get("PATH", ""),
        "VISIONIQ_ENVIRONMENT": "development",
        "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
        "VISIONIQ_EMAIL_BACKEND": "file",
        "VISIONIQ_EMAIL_FILE_DIR": str(tmp_path / "mail"),
        "VISIONIQ_LOG_FORMAT": "json",
    }


@pytest.mark.integration
def test_the_notifier_process_starts_and_stops_on_sigterm(
    tmp_path: Path, clean_database: None
) -> None:
    import json
    import signal
    import subprocess
    import sys

    process = subprocess.Popen(
        [sys.executable, "-m", "visioniq.worker.outbox_dispatcher"],
        cwd=tmp_path,  # no .env here: only the settings above apply
        env=_notifier_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        assert process.stdout is not None
        events: list[str] = []
        while "notifier_started" not in events:
            line = process.stdout.readline()
            assert line, f"notifier exited early: {events}"
            if line.startswith(b"{"):
                events.append(json.loads(line)["event"])
        process.send_signal(signal.SIGTERM)
        remaining, _ = process.communicate(timeout=20)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        if process.stdout is not None:
            process.stdout.close()
    events += [
        json.loads(line)["event"] for line in remaining.splitlines() if line.startswith(b"{")
    ]
    assert process.returncode == 0
    assert "housekeeping_pruned" in events
    # SIGTERM may arrive mid-pass: the current pass finishes, then the process stops.
    assert events.index("notifier_stopping") > events.index("notifier_started")
    assert events[-1] == "notifier_stopped"


def test_the_health_check_command_reports_a_notifier_that_is_not_running(
    tmp_path: Path, migrated_database_url: str
) -> None:
    """The command a container health check runs. With no notifier here it must not pass (the
    live process is checked in test_notifier_health.py)."""
    import json
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "visioniq.worker.outbox_dispatcher", "--check"],
        cwd=tmp_path,
        env=_notifier_env(tmp_path),
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1
    status = json.loads(result.stdout.splitlines()[-1])
    assert status["status"] == "unhealthy"
    assert status["heartbeat"] is None
    assert status["backlog"] is not None  # the database answered; the loop is what is missing


@pytest.mark.integration
def test_the_run_loop_claims_again_at_once_after_a_claim(sessions: sessionmaker[Session]) -> None:
    """After claiming an event the loop looks for the next one straight away; it waits for the
    poll interval (5 s) only when nothing was due."""
    for n in range(3):
        new_registration(f"queued{n}@example.com")
    sender = ScriptedSender()
    dispatcher = make_dispatcher(sessions, sender)
    stop = threading.Event()
    runner = threading.Thread(target=outbox_dispatcher.run, args=(dispatcher, stop))
    started = time.monotonic()
    runner.start()
    while len(sender.calls) < 3 and time.monotonic() - started < 10:
        time.sleep(0.02)
    elapsed = time.monotonic() - started
    stop.set()
    runner.join(10)
    assert len(sender.calls) == 3
    assert elapsed < DEFAULT_TIMING.poll_interval_s  # no poll wait between the three claims
