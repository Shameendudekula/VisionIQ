"""The SMTP child process and its supervisor (ADR-0010 §6; tests S1-S11 and the stall tests).

What these tests check: the child's own progress (timestamped with the system-wide monotonic
clock), its exit status and process state, the parent's classification, and secondary
observations at a scripted fake server. What they do not check: network-level guarantees.
Bytes handed to the kernel before the deadline may still arrive later (N1), and acceptance after
a lost reply is unknowable (N2); no assertion here claims otherwise.

Timing (security review F13): tests that check the deadline is enforced use deadlines of about
1.5 s, and :data:`TOLERANCE_S` covers process start-up and scheduling on the test machine
(measured start-up is about 20-40 ms). Tests whose outcome must come from the server's replies
(acceptance, refusals, protocol and TLS errors) use :data:`CONVERSATION_DEADLINE_S` instead: with
1.5 s, the soft deadline (D - 1 s) left only about 0.5 s for a whole conversation, so a slow
moment could turn the expected outcome into a timeout. A conversation finishes in well under a
second either way, so the longer deadline costs nothing unless something hangs.
"""

import ast
import json
import signal
import ssl
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_smtp import STALL, FakeSmtpServer, Script
from visioniq.modules.notifications import smtp_child
from visioniq.modules.notifications.deadline import DispatchTiming, SendDeadline
from visioniq.modules.notifications.email import (
    OutgoingEmail,
    SmtpSender,
    SmtpTransport,
    compose_verification_email,
)
from visioniq.modules.notifications.models import OutboxError
from visioniq.modules.notifications.results import SendOutcome, SendResult
from visioniq.modules.notifications.supervisor import (
    SMTP_CHILD_COMMAND,
    SMTP_CHILD_PATH,
    ChildReport,
    classify,
    run_smtp_child,
)

LAUNCHER = Path(__file__).parent / "support" / "smtp_child_faults.py"
TOLERANCE_S = 0.5
DEADLINE_S = 1.5
CONVERSATION_DEADLINE_S = 10.0
TOKEN = "SentinelTokenValue_0123456789abcdefghijkLMN"  # 43 base64url characters


def deadline_in(seconds: float) -> SendDeadline:
    now_m, now_w, now_db = time.monotonic(), time.time(), datetime.now(UTC)
    return SendDeadline(
        event_id=uuid.uuid4(),
        lease_token=uuid.uuid4(),
        lease_expires_at=now_db + timedelta(seconds=seconds + 30),
        db_now=now_db,
        m0=now_m,
        m1=now_m,
        monotonic_s=now_m + seconds,
        wall_s=now_w + seconds,
    )


def message() -> OutgoingEmail:
    return compose_verification_email(
        to="someone@example.com",
        token=TOKEN,
        public_app_url="http://localhost:3000",
        email_from="VisionIQ <no-reply@visioniq.example.com>",
    )


def sender(port: int, security: str = "none", **transport: Any) -> SmtpSender:
    host = transport.pop("host", "127.0.0.1")
    return SmtpSender(
        SmtpTransport(host=host, port=port, security=security, **transport),
        timing=DispatchTiming(),
    )


def send(
    port: int,
    *,
    seconds: float = DEADLINE_S,
    security: str = "none",
    command: tuple[str, ...] | list[str] = SMTP_CHILD_COMMAND,
    env: dict[str, str] | None = None,
    **transport: Any,
) -> tuple[ChildReport, SendResult, SendDeadline]:
    deadline = deadline_in(seconds)
    payload = sender(port, security, **transport).payload(message())
    report = run_smtp_child(payload, deadline, kill_grace_s=2.0, command=command, env=env)
    return report, classify(report), deadline


def fault(spec: str) -> list[str]:
    return [sys.executable, "-I", "-S", str(LAUNCHER), spec]


def spawn(command: list[str] | tuple[str, ...], deadline: SendDeadline) -> subprocess.Popen[bytes]:
    """Start a child without writing its payload (the parent never gets to it)."""
    return subprocess.Popen(  # noqa: S603 - fixed test command
        [*command, *deadline.child_argv()],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        env={},
    )


def reap(process: "subprocess.Popen[bytes]") -> None:
    """Kill (if still running), reap, and close every pipe of a test-spawned process."""
    if process.poll() is None:
        process.kill()
    process.wait()
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            stream.close()


def next_json(stream: Any) -> dict[str, Any]:
    """The next JSON line from a harness's stdout (its console log lines are skipped)."""
    while True:
        line = stream.readline()
        assert line, "harness ended without output"
        if line.startswith(b"{"):
            return dict(json.loads(line))


def progress(raw: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]


def assert_nothing_started_after(report: ChildReport, deadline: SendDeadline) -> None:
    for event in report.events:
        if str(event["stage"]).endswith("_started"):
            assert event["t"] < deadline.monotonic_s, event


@pytest.fixture
def server() -> Iterator[FakeSmtpServer]:
    with FakeSmtpServer() as fake:
        yield fake


# ── Clean sends ───────────────────────────────────────────────


def test_clean_send_is_accepted(server: FakeSmtpServer) -> None:
    report, result, deadline = send(server.port, seconds=CONVERSATION_DEADLINE_S)

    assert result.outcome is SendOutcome.SENT
    assert result.error is None
    assert report.exit_status == 0
    assert not report.killed_by_parent
    stages = report.stages()
    assert stages[:3] == ["armed", "dns_started", "connect_started"]
    assert stages[-5:] == [
        "body_started",
        "terminator_started",
        "final_reply",
        "command_started",
        "done",
    ]
    commands = [e["command"] for e in report.events if e["stage"] == "command_started"]
    assert commands == ["greeting", "EHLO", "MAIL", "RCPT", "DATA", "QUIT"]
    assert [verb for _, verb in server.observed.commands] == [
        "EHLO",
        "MAIL",
        "RCPT",
        "DATA",
        "QUIT",
    ]
    delivered = bytes(server.observed.messages[0])
    assert b"Subject: Verify your email address for VisionIQ" in delivered
    assert f"http://localhost:3000/verify-email#token={TOKEN}".encode() in delivered
    assert_nothing_started_after(report, deadline)


def test_progress_never_contains_the_payload(tls_files: tuple[Path, Path]) -> None:
    # Credentials only ever travel over TLS (B6), so this runs over STARTTLS.
    cert, key = tls_files
    script = Script(
        tls_context=_server_context(cert, key), username="mailer", password="smtp-sentinel-secret"
    )
    with FakeSmtpServer(script) as fake:
        report, result, _ = send(
            fake.port,
            seconds=CONVERSATION_DEADLINE_S,
            security="starttls",
            host="localhost",
            username="mailer",
            password="smtp-sentinel-secret",
            env={"SSL_CERT_FILE": str(cert)},
        )
        assert fake.observed.auth == ["PLAIN"]
    assert result.outcome is SendOutcome.SENT
    text = json.dumps(report.events)
    for secret in ("smtp-sentinel-secret", "mailer", TOKEN, "someone@example.com"):
        assert secret not in text


def test_wrong_smtp_credentials_are_a_permanent_refusal(tls_files: tuple[Path, Path]) -> None:
    # Credentials only ever travel over TLS (B6), so the refusal is exercised over STARTTLS.
    cert, key = tls_files
    script = Script(tls_context=_server_context(cert, key), username="mailer", password="right")
    with FakeSmtpServer(script) as fake:
        _report, result, _ = send(
            fake.port,
            seconds=CONVERSATION_DEADLINE_S,
            security="starttls",
            host="localhost",
            username="mailer",
            password="wrong",
            env={"SSL_CERT_FILE": str(cert)},
        )
        assert fake.observed.auth == ["PLAIN"]
        assert fake.observed.marker_at is None
    assert result.outcome is SendOutcome.PERMANENT


def test_credentials_are_never_sent_without_tls(server: FakeSmtpServer) -> None:
    """Backstop for the settings rule: with security "none", a payload that carries credentials
    is refused before any connection, so not even the greeting is read."""
    report, _result, _ = send(
        server.port, seconds=CONVERSATION_DEADLINE_S, username="mailer", password="secret"
    )
    error = report.last("error")
    assert error is not None
    assert error["kind"] == "protocol"
    assert server.observed.connections == []
    assert server.observed.auth == []


def test_dot_stuffing_and_line_endings() -> None:
    body = smtp_child.dot_stuffed(".leading dot\nplain\r\n..two\rbare cr\n.\n")
    assert body == b"..leading dot\r\nplain\r\n...two\r\nbare cr\r\n..\r\n"
    assert b"\r\n.\r\n" not in b"\r\n" + body  # the body can never end the data early


# ── Start-up: S1-S8, S11 ──────────────────────────────────────


def test_s1_armed_report_shows_a_clean_isolated_start(server: FakeSmtpServer) -> None:
    report, _result, _ = send(server.port)
    armed = report.events[0]
    assert armed["stage"] == "armed"
    assert armed["sigalrm_default"] is True
    assert armed["sigalrm_unblocked"] is True
    assert armed["threads"] == 1
    assert armed["isolated"] is True
    assert armed["no_site"] is True
    assert armed["network_modules"] == []
    assert armed["extra_fds"] == []  # nothing inherited, although this process has many open
    assert armed["refused_before_arming"] == 0
    assert 0 < armed["timer_s"] <= DEADLINE_S


def test_s2_inherited_ignore_and_block_are_undone(server: FakeSmtpServer) -> None:
    """The parent ignores and blocks SIGALRM, then execs the child: the child still dies by
    SIGALRM at its deadline (here it waits forever for a payload that never comes)."""
    deadline = deadline_in(DEADLINE_S)
    child = spawn(fault("inherit_ignored_blocked_alarm"), deadline)
    try:
        status = child.wait(timeout=DEADLINE_S + 5)
        ended = time.monotonic()
        assert status == -signal.SIGALRM
        assert deadline.monotonic_s - 0.05 <= ended <= deadline.monotonic_s + TOLERANCE_S
        armed = progress(child.stdout.read() if child.stdout else b"")
        assert armed[0]["sigalrm_default"] is True
        assert armed[0]["sigalrm_unblocked"] is True
    finally:
        reap(child)
    assert server.observed.connections == []


@pytest.mark.parametrize("spec", ["setitimer_fails", "getitimer_not_armed", "sigmask_fails"])
def test_s3_s4_a_deadline_that_cannot_be_armed_means_no_send(
    server: FakeSmtpServer, spec: str
) -> None:
    report, result, _ = send(server.port, command=fault(spec))
    assert report.exit_status == smtp_child.EXIT_DEADLINE_UNAVAILABLE
    assert report.events == []  # not even "armed": nothing network-related happened
    assert result.outcome is SendOutcome.TEMPORARY
    assert server.observed.connections == []


def test_s5_the_audit_guard_refuses_network_before_arming(server: FakeSmtpServer) -> None:
    report, result, _ = send(server.port, command=fault(f"network_before_arming:{server.port}"))
    assert report.exit_status == smtp_child.EXIT_DEADLINE_UNAVAILABLE
    assert result.outcome is SendOutcome.TEMPORARY
    time.sleep(0.2)
    assert server.observed.connections == []


def test_s6_a_passed_deadline_exits_without_network(server: FakeSmtpServer) -> None:
    deadline = deadline_in(-1.0)
    child = spawn(SMTP_CHILD_COMMAND, deadline)
    try:
        out, _ = child.communicate(timeout=10)  # stdin stays empty: the child must not need it
    finally:
        reap(child)
    assert child.returncode == smtp_child.EXIT_DEADLINE_PASSED
    assert out == b""
    assert server.observed.connections == []


def test_s7_a_parent_that_never_sends_the_payload_cannot_keep_the_child(
    server: FakeSmtpServer,
) -> None:
    deadline = deadline_in(DEADLINE_S)
    child = spawn(SMTP_CHILD_COMMAND, deadline)  # stdin open, never written: like a paused parent
    try:
        status = child.wait(timeout=DEADLINE_S + 5)
        assert status == -signal.SIGALRM
        assert time.monotonic() <= deadline.monotonic_s + TOLERANCE_S
        events = progress(child.stdout.read() if child.stdout else b"")
        assert [e["stage"] for e in events] == ["armed"]
    finally:
        reap(child)
    assert server.observed.connections == []


def test_s8_the_first_connection_follows_arming(server: FakeSmtpServer) -> None:
    """Secondary observation (same system-wide monotonic clock), not a proof."""
    report, _result, _ = send(server.port)
    assert server.observed.connections[0] > report.events[0]["t"]


def test_s11_the_child_script_is_isolated_and_ordered() -> None:
    tree = ast.parse(SMTP_CHILD_PATH.read_text())
    allowed = {
        "base64", "contextlib", "json", "math", "os", "signal", "socket", "ssl", "struct",
        "sys", "threading", "time", "typing",
    }  # fmt: skip
    network = {"socket", "ssl", "smtplib", "base64", "struct"}

    imported: list[tuple[int, str, bool]] = []  # (line, module, inside TYPE_CHECKING/main)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [(node.lineno, alias.name.split(".")[0], False) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            imported.append((node.lineno, node.module.split(".")[0], False))
    assert {module for _, module, _ in imported} <= allowed  # standard library only, no visioniq

    # Top-level statements before the audit hook: docstring, `import sys`, and definitions.
    body = tree.body
    hook_index = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.If) and "addaudithook" in ast.unparse(node)
    )
    for node in body[:hook_index]:
        assert isinstance(node, ast.Expr | ast.Import | ast.ClassDef | ast.FunctionDef), node
        if isinstance(node, ast.Import):
            assert [alias.name for alias in node.names] == ["sys"]

    # Network modules: imported at run time only in the final __main__ block, after prepare().
    main_block = body[-1]
    assert isinstance(main_block, ast.If)
    assert "__main__" in ast.unparse(main_block.test)
    calls = [ast.unparse(stmt) for stmt in main_block.body]
    assert calls[0].startswith("_deadline, _payload = prepare()")
    late = {
        alias.name
        for stmt in main_block.body
        if isinstance(stmt, ast.Import)
        for alias in stmt.names
    }
    assert {"socket", "ssl", "base64", "struct"} <= late
    for node in body[:-1]:
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = (
                {alias.name for alias in node.names}
                if isinstance(node, ast.Import)
                else {node.module or ""}
            )
            assert not names & network, ast.unparse(node)


# ── Stalls and slow servers: the child stops by itself ────────


@pytest.mark.parametrize(
    ("script", "security", "last_command"),
    [
        (Script(greeting=None), "none", "greeting"),
        (Script(codes={"RCPT": STALL}), "none", "RCPT"),
        (Script(codes={"STARTTLS": 220}), "starttls", None),  # 220, then no TLS handshake
        (Script(implicit_tls_stall=True), "ssl", None),
        (Script(drip_s=0.3), "none", "greeting"),  # one byte at a time: per-recv timeouts
    ],
    ids=["greeting", "command_reply", "starttls_handshake", "implicit_tls", "byte_drip"],
)
def test_stalls_end_by_the_deadline_as_temporary(
    script: Script, security: str, last_command: str | None
) -> None:
    with FakeSmtpServer(script) as fake:
        report, result, deadline = send(fake.port, security=security)
        ended = time.monotonic()
    assert ended <= deadline.monotonic_s + TOLERANCE_S
    assert result.outcome is SendOutcome.TEMPORARY
    assert result.error is OutboxError.TIMEOUT
    assert "terminator_started" not in report.stages()
    assert not report.killed_by_parent  # the child stopped itself
    assert_nothing_started_after(report, deadline)
    if last_command is not None:
        commands = [e["command"] for e in report.events if e["stage"] == "command_started"]
        assert commands[-1] == last_command


def test_a_stall_after_the_end_of_data_marker_is_unknown() -> None:
    with FakeSmtpServer(Script(codes={"FINAL": STALL})) as fake:
        report, result, deadline = send(fake.port)
        assert fake.observed.marker_at is not None  # the server did receive the message
    assert result.outcome is SendOutcome.UNKNOWN
    assert result.error is OutboxError.UNKNOWN
    assert "terminator_started" in report.stages()
    assert report.last("final_reply") is None
    assert_nothing_started_after(report, deadline)


@pytest.mark.parametrize(
    ("codes", "greeting", "outcome", "marker_sent"),
    [
        ({"FINAL": 451}, "220 ok", SendOutcome.TEMPORARY, True),
        ({"FINAL": 554}, "220 ok", SendOutcome.PERMANENT, True),
        ({"RCPT": 550}, "220 ok", SendOutcome.PERMANENT, False),
        ({"MAIL": 452}, "220 ok", SendOutcome.TEMPORARY, False),
        ({}, "421 busy", SendOutcome.TEMPORARY, False),
    ],
)
def test_server_replies_are_classified(
    codes: dict[str, int | str], greeting: str, outcome: SendOutcome, marker_sent: bool
) -> None:
    with FakeSmtpServer(Script(codes=codes, greeting=greeting)) as fake:
        _report, result, _ = send(fake.port, seconds=CONVERSATION_DEADLINE_S)
        assert (fake.observed.marker_at is not None) is marker_sent
    assert result.outcome is outcome


def test_required_starttls_that_is_not_offered_sends_nothing_in_plaintext() -> None:
    with FakeSmtpServer(Script(offer_starttls=False)) as fake:
        report, result, _ = send(
            fake.port,
            seconds=CONVERSATION_DEADLINE_S,
            security="starttls",
            username="u",
            password="p",
        )
        assert [verb for _, verb in fake.observed.commands] == ["EHLO"]
    assert result.outcome is SendOutcome.TEMPORARY
    error = report.last("error")
    assert error is not None
    assert error["kind"] == "protocol"


def test_data_pipelined_after_the_starttls_reply_is_refused() -> None:
    """Bytes arriving with the "220" STARTTLS reply were sent before encryption; treating them
    as replies after the handshake would let an attacker inject responses. The client stops."""
    script = Script(starttls_injection=b"250-injected\r\n250 AUTH PLAIN\r\n")
    with FakeSmtpServer(script) as fake:
        report, result, _ = send(
            fake.port,
            seconds=CONVERSATION_DEADLINE_S,
            security="starttls",
            username="u",
            password="p",
        )
        time.sleep(0.2)
        assert fake.observed.auth == []
        assert [verb for _, verb in fake.observed.commands] == ["EHLO", "STARTTLS"]
    assert result.outcome is SendOutcome.TEMPORARY
    error = report.last("error")
    assert error is not None
    assert error["kind"] == "protocol"
    assert "tls_started" not in report.stages()  # no handshake over a poisoned buffer


def test_an_oversized_reply_line_is_refused() -> None:
    with FakeSmtpServer(Script(greeting="220 " + "x" * 10_000)) as fake:
        report, result, _ = send(fake.port, seconds=CONVERSATION_DEADLINE_S)
        assert [verb for _, verb in fake.observed.commands] == []
    assert result.outcome is SendOutcome.TEMPORARY
    error = report.last("error")
    assert error is not None
    assert error["kind"] == "protocol"


def test_an_aborted_connection_is_reset_not_closed_gracefully() -> None:
    """SO_LINGER(1, 0): when the child gives up at its soft deadline, closing the socket resets
    the connection and discards any unsent buffered data, instead of a graceful FIN."""
    with FakeSmtpServer(Script(greeting=None)) as fake:
        _report, result, _ = send(fake.port)
        deadline_at = time.monotonic() + 3
        while not fake.observed.ended and time.monotonic() < deadline_at:
            time.sleep(0.02)
        ended = [how for _, how in fake.observed.ended]
    assert result.error is OutboxError.TIMEOUT
    assert ended == ["reset"]


@pytest.fixture(scope="module")
def tls_files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    directory = tmp_path_factory.mktemp("tls")
    cert, key = directory / "cert.pem", directory / "key.pem"
    try:
        subprocess.run(  # noqa: S603
            [  # noqa: S607 - the system openssl CLI, test setup only
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(key), "-out", str(cert), "-days", "1",
                "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("openssl is not available to create a test certificate")
    return cert, key


def _server_context(cert: Path, key: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


def test_starttls_with_a_trusted_certificate_delivers(tls_files: tuple[Path, Path]) -> None:
    cert, key = tls_files
    script = Script(tls_context=_server_context(cert, key), username="u", password="p")
    with FakeSmtpServer(script) as fake:
        report, result, _ = send(
            fake.port,
            seconds=CONVERSATION_DEADLINE_S,
            security="starttls",
            host="localhost",
            username="u",
            password="p",
            env={"SSL_CERT_FILE": str(cert)},  # trust the test CA (read by OpenSSL, not Python)
        )
        assert fake.observed.auth == ["PLAIN"]  # credentials only after TLS
    assert result.outcome is SendOutcome.SENT
    assert "tls_started" in report.stages()


def test_an_untrusted_certificate_is_refused_before_any_credentials(
    tls_files: tuple[Path, Path],
) -> None:
    cert, key = tls_files
    script = Script(tls_context=_server_context(cert, key))
    with FakeSmtpServer(script) as fake:
        report, result, _ = send(
            fake.port,
            seconds=CONVERSATION_DEADLINE_S,
            security="starttls",
            host="localhost",
            username="u",
            password="p",
        )
        assert fake.observed.auth == []
        assert [verb for _, verb in fake.observed.commands] == ["EHLO", "STARTTLS"]
    assert result.outcome is SendOutcome.TEMPORARY
    assert result.error is OutboxError.CONNECTION
    assert report.last("error") is not None


# ── Address lookup and connect ────────────────────────────────


def test_a_failed_address_lookup_is_a_quick_temporary_failure() -> None:
    started = time.monotonic()
    report, result, _ = send(25, host="no-such-host.invalid")
    assert result.outcome is SendOutcome.TEMPORARY
    assert result.error is OutboxError.CONNECTION
    assert report.stages()[-2:] == ["dns_started", "error"]
    assert time.monotonic() - started < DEADLINE_S


@pytest.mark.parametrize("spec", ["dns_hangs", "connect_hangs"])
def test_a_hanging_lookup_or_connect_is_ended_by_the_kernel_timer(
    server: FakeSmtpServer, spec: str
) -> None:
    """Blocked inside C code that no socket timeout bounds: only ITIMER_REAL ends it."""
    report, result, deadline = send(server.port, command=fault(spec))
    assert report.exit_status == -signal.SIGALRM
    assert not report.killed_by_parent
    assert result.outcome is SendOutcome.TEMPORARY
    assert result.error is OutboxError.TIMEOUT
    assert report.duration_s <= DEADLINE_S + TOLERANCE_S
    assert_nothing_started_after(report, deadline)


def test_an_unroutable_connect_is_bounded_by_the_deadline() -> None:
    """Best effort: depending on the network this fails at once or hangs until the deadline."""
    report, result, deadline = send(25, host="10.255.255.1")
    assert result.outcome is SendOutcome.TEMPORARY
    assert report.duration_s <= DEADLINE_S + TOLERANCE_S
    assert_nothing_started_after(report, deadline)


# ── Parent supervision ────────────────────────────────────────


def test_the_parent_kills_and_reaps_a_child_whose_timer_was_neutralised(
    server: FakeSmtpServer,
) -> None:
    report, result, _ = send(server.port, command=fault("hang_after_arming"))
    assert report.killed_by_parent
    assert report.exit_status == -signal.SIGKILL
    assert DEADLINE_S + 2.0 - 0.05 <= report.duration_s <= DEADLINE_S + 2.0 + TOLERANCE_S
    assert result.outcome is SendOutcome.TEMPORARY
    assert result.error is OutboxError.TIMEOUT


def test_the_child_receives_exactly_the_deadline_it_was_given() -> None:
    script = "import json, sys; print(json.dumps({'stage': 'argv', 'argv': sys.argv[1:]}))"
    echo = [sys.executable, "-I", "-S", "-c", script]
    deadline = deadline_in(DEADLINE_S)
    payload = sender(25).payload(message())
    report = run_smtp_child(payload, deadline, kill_grace_s=2.0, command=echo)
    assert report.events == [{"stage": "argv", "argv": list(deadline.child_argv())}]
    assert float(deadline.child_argv()[0]) == deadline.monotonic_s  # repr round-trips exactly
    assert float(deadline.child_argv()[1]) == deadline.wall_s


def test_s9_a_paused_parent_does_not_extend_the_child(server: FakeSmtpServer) -> None:
    """SIGSTOP the parent mid-conversation. The child must stop on its own by its deadline
    (becoming a zombie, since its parent cannot reap it), and the parent, once resumed, reaps
    it and classifies the outcome. No claim is made about bytes arriving at the server."""
    server.script.reply_delay_s = 1.0  # slow replies: the conversation outlasts the deadline
    harness = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "tests.support.supervise_harness", str(server.port), "2.5"],
        stdout=subprocess.PIPE,
        cwd=Path(__file__).parents[1],
    )
    try:
        assert harness.stdout is not None
        child_pid = next_json(harness.stdout)["child_pid"]
        assert server.connected.wait(5)
        harness.send_signal(signal.SIGSTOP)
        stopped_at = time.monotonic()
        time.sleep(2.5 + TOLERANCE_S)
        state = (
            subprocess.run(  # noqa: S603
                ["/bin/ps", "-o", "stat=", "-p", str(child_pid)], capture_output=True, check=False
            )
            .stdout.decode()
            .strip()
        )
        assert state.startswith("Z"), state  # terminated by itself while the parent was stopped
        assert time.monotonic() - stopped_at >= 2.5
        harness.send_signal(signal.SIGCONT)
        summary = next_json(harness.stdout)
        assert harness.wait(timeout=10) == 0
    finally:
        reap(harness)
    assert summary["killed_by_parent"] is False
    assert summary["exit_status"] in (0, -signal.SIGALRM)  # soft deadline or kernel timer
    assert summary["outcome"] == "temporary"
    for event in summary["events"]:
        if event["stage"].endswith("_started"):
            assert event["t"] < summary["deadline"]


def test_s10_a_failed_terminator_progress_write_means_no_marker(server: FakeSmtpServer) -> None:
    deadline = deadline_in(3.0)
    child = subprocess.Popen(  # noqa: S603
        [*fault("slow_terminator_progress"), *deadline.child_argv()],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        env={},
    )
    try:
        assert child.stdin is not None
        assert child.stdout is not None
        child.stdin.write(sender(server.port).payload(message()))
        child.stdin.close()
        seen: list[str] = []
        while True:
            line = child.stdout.readline()
            assert line, f"child ended early after {seen}"
            seen.append(json.loads(line)["stage"])
            if seen[-1] == "body_started":
                break
        child.stdout.close()  # the parent "dies" before terminator_started can be written
        child.wait(timeout=10)
    finally:
        reap(child)
    time.sleep(0.3)
    assert server.observed.marker_at is None  # the end-of-data marker was never sent
    assert b"\r\n.\r\n" not in bytes(server.observed.data) + server.observed.data[-3:]


# ── Classification (no processes) ─────────────────────────────


def _report(*events: dict[str, Any], status: int | None = 0, killed: bool = False) -> ChildReport:
    return ChildReport(events=list(events), exit_status=status, killed_by_parent=killed)


_S, _E = SendOutcome, OutboxError
_CLASSIFICATION = [
    (_report({"stage": "final_reply", "code": 250}), _S.SENT, None),
    (_report({"stage": "final_reply", "code": 550}), _S.PERMANENT, _E.PERMANENT),
    (_report({"stage": "final_reply", "code": 421}), _S.TEMPORARY, _E.TEMPORARY),
    (_report({"stage": "final_reply", "code": 354}), _S.UNKNOWN, _E.UNKNOWN),
    (_report({"stage": "terminator_started"}, status=-9, killed=True), _S.UNKNOWN, _E.UNKNOWN),
    (_report({"stage": "terminator_started"}, status=-14), _S.UNKNOWN, _E.UNKNOWN),
    (_report({"stage": "body_started"}, status=-14), _S.TEMPORARY, _E.TIMEOUT),
    (_report({"stage": "rejected", "code": 550}), _S.PERMANENT, _E.PERMANENT),
    (_report({"stage": "rejected", "code": 451}), _S.TEMPORARY, _E.TEMPORARY),
    (_report({"stage": "error", "kind": "connection"}), _S.TEMPORARY, _E.CONNECTION),
    (_report({"stage": "error", "kind": "deadline"}), _S.TEMPORARY, _E.TIMEOUT),
    (_report(status=smtp_child.EXIT_DEADLINE_UNAVAILABLE), _S.TEMPORARY, _E.TEMPORARY),
    (_report(status=None, killed=True), _S.TEMPORARY, _E.TIMEOUT),
]


@pytest.mark.parametrize(("report", "outcome", "error"), _CLASSIFICATION)
def test_classification(
    report: ChildReport, outcome: SendOutcome, error: OutboxError | None
) -> None:
    result = classify(report)
    assert (result.outcome, result.error) == (outcome, error)


def test_the_payload_is_capped_at_8_kib() -> None:
    oversized = OutgoingEmail(
        mail_from="a@example.com", rcpt_to="b@example.com", message="x" * 9000
    )
    with pytest.raises(ValueError, match="limit"):
        sender(25).payload(oversized)
