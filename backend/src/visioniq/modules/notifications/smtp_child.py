"""Standalone SMTP send child (Phase 2.3; ADR-0010, docs/security.md "Email delivery").

The notifier starts one child per email:
``python -I -S smtp_child.py <deadline_monotonic> <deadline_wall>`` (see ``supervisor.py``).
This file is a self-contained script. It imports **nothing from VisionIQ** and only standard
library modules, so nothing but CPython's own start-up runs before its first statement.

Start-up order (each step before the next):

1. An audit hook refuses every ``socket.*`` operation until the deadline timer is armed.
2. ``SIGALRM`` is reset to its default action (an inherited ``SIG_IGN`` survives ``exec``) and
   ``SIGPIPE`` is ignored (a write to a dead parent then fails instead of killing the child).
3. ``SIGALRM`` is unblocked (the blocked-signal mask is inherited across ``exec``).
4. Self-check: default ``SIGALRM`` action, ``SIGALRM`` not blocked, one thread, isolated
   (``-I``) and no-site (``-S``) flags, no network module loaded, no inherited descriptor
   beyond 0-2.
5. ``ITIMER_REAL`` is armed for the time left until the deadline. When it expires the kernel
   terminates the child (default ``SIGALRM`` action), even inside blocking C code and whether or
   not the parent is scheduled.

Any failure in 2-5 exits with :data:`EXIT_DEADLINE_UNAVAILABLE` before any network operation;
an already-passed deadline exits with :data:`EXIT_DEADLINE_PASSED`. Only then are the payload
(stdin, at most 8 KiB: SMTP settings, credentials, envelope and message) read and the network
modules imported.

During the conversation every step checks a soft deadline one second before the hard one, and
every socket operation's timeout is the time left until it. Progress goes to stdout as JSON lines
(stage names and status codes only; never the payload). The end-of-message marker is written
only after ``terminator_started`` has been written to the parent; if that write fails the child
stops without sending the marker, so the server cannot have accepted the message.

What this guarantees and what it cannot (network delivery, acceptance after a lost reply,
whole-system suspend) is documented in ADR-0010.

Why a small SMTP client here instead of :mod:`smtplib`: the deadline must bound *every* read, but
``smtplib`` reads replies through a buffered file object, so a socket timeout limits each
underlying ``recv`` rather than the whole reply, and a server sending one byte at a time could
stretch a reply far past the deadline. Fixing that would mean overriding private ``smtplib``
methods. ``smtplib.SMTP.data()`` also writes the body and the end-of-data marker together, but
the marker must be sent only after ``terminator_started`` has reached the parent. The client below
uses only ``socket`` and ``ssl``, recomputes the timeout before every ``recv``, bounds reply
lines and counts, refuses data pipelined with the STARTTLS reply, and sets ``SO_LINGER(1, 0)``.
Each of these is covered by ``tests/test_smtp_child.py``.
"""

import sys


class _Guard:
    armed = False
    refused = 0


def _audit_guard(event: str, _args: tuple[object, ...]) -> None:
    if not _Guard.armed and event.startswith("socket."):
        _Guard.refused += 1
        raise RuntimeError("network operation refused: the deadline timer is not armed")


if __name__ == "__main__":
    sys.addaudithook(_audit_guard)

import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from typing import TYPE_CHECKING, Any, NoReturn  # noqa: E402

if TYPE_CHECKING:
    import base64
    import socket
    import ssl
    import struct

EXIT_DEADLINE_UNAVAILABLE = 10
EXIT_DEADLINE_PASSED = 11
EXIT_PAYLOAD_INVALID = 12
MAX_PAYLOAD_BYTES = 8192
SOFT_MARGIN_S = 1.0
MAX_REPLY_LINE_BYTES = 4096
MAX_REPLY_LINES = 100
NETWORK_MODULES = ("socket", "_socket", "ssl", "_ssl", "smtplib")
_FD_SCAN_LIMIT = 1024
_SECURITY_MODES = ("starttls", "ssl", "none")


class _DeadlinePassedError(Exception):
    pass


class _SoftDeadlineError(Exception):
    """The soft deadline (one second before the hard one) has passed: start nothing new."""


class _RejectedError(Exception):
    def __init__(self, command: str, code: int) -> None:
        super().__init__(command)
        self.command = command
        self.code = code


class _ProtocolError(Exception):
    pass


class Deadline:
    """The absolute deadline, as both a monotonic and a wall-clock timestamp."""

    def __init__(self, monotonic_s: float, wall_s: float) -> None:
        self.monotonic_s = monotonic_s
        self.wall_s = wall_s

    def remaining(self, margin_s: float = 0.0) -> float:
        return min(
            self.monotonic_s - margin_s - time.monotonic(), self.wall_s - margin_s - time.time()
        )

    def soft_remaining(self) -> float:
        """Seconds until the soft deadline; raises once it has passed."""
        left = self.remaining(SOFT_MARGIN_S)
        if left <= 0:
            raise _SoftDeadlineError
        return left


def emit(stage: str, **fields: object) -> None:
    """Write one progress line to the parent. Raises (``SIGPIPE`` is ignored) if the parent has
    closed its end, which callers treat as "stop now"."""
    record = {"stage": stage, "t": time.monotonic(), **fields}
    data = memoryview((json.dumps(record, separators=(",", ":")) + "\n").encode("ascii"))
    while data:
        written = os.write(1, data)
        data = data[written:]


def _open_descriptors() -> list[int]:
    found = []
    for fd in range(3, _FD_SCAN_LIMIT):
        try:
            os.fstat(fd)
        except OSError:
            continue
        found.append(fd)
    return found


def self_check() -> dict[str, object]:
    report: dict[str, object] = {
        "sigalrm_default": signal.getsignal(signal.SIGALRM) is signal.SIG_DFL,
        "sigalrm_unblocked": signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK, ()),
        "threads": threading.active_count(),
        "isolated": bool(sys.flags.isolated),
        "no_site": bool(sys.flags.no_site),
        "network_modules": [name for name in NETWORK_MODULES if name in sys.modules],
        "extra_fds": _open_descriptors(),
    }
    healthy = (
        report["sigalrm_default"] is True
        and report["sigalrm_unblocked"] is True
        and report["threads"] == 1
        and report["isolated"] is True
        and report["no_site"] is True
        and report["network_modules"] == []
        and report["extra_fds"] == []
    )
    if not healthy:
        raise RuntimeError("self-check failed")
    return report


def arm(argv: list[str]) -> tuple[Deadline, dict[str, object]]:
    """Steps 2-5 of the start-up order. Raises on any failure; never touches the network."""
    if len(argv) != 3:
        raise ValueError("expected <deadline_monotonic> <deadline_wall>")
    deadline = Deadline(float(argv[1]), float(argv[2]))
    if not (math.isfinite(deadline.monotonic_s) and math.isfinite(deadline.wall_s)):
        raise ValueError("deadline must be finite")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    report = self_check()
    remaining = deadline.remaining()
    if remaining <= 0:
        raise _DeadlinePassedError
    signal.setitimer(signal.ITIMER_REAL, remaining)
    armed_for, _interval = signal.getitimer(signal.ITIMER_REAL)
    if not armed_for > 0:
        raise RuntimeError("the deadline timer is not armed")
    report["timer_s"] = armed_for
    report["refused_before_arming"] = _Guard.refused
    _Guard.armed = True  # only now may socket operations run
    return deadline, report


def timer_still_armed() -> bool:
    armed_for, _interval = signal.getitimer(signal.ITIMER_REAL)
    return signal.getsignal(signal.SIGALRM) is signal.SIG_DFL and armed_for > 0


def read_payload() -> dict[str, Any]:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(0, 4096)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_PAYLOAD_BYTES:
            raise ValueError("payload too large")
        chunks.append(chunk)
    payload = json.loads(b"".join(chunks))
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    for key in ("host", "helo", "mail_from", "rcpt_to", "message", "username", "password"):
        if not isinstance(payload.get(key), str):
            raise ValueError(f"payload.{key} must be a string")
    if not isinstance(payload.get("port"), int) or payload.get("security") not in _SECURITY_MODES:
        raise ValueError("invalid transport settings")
    for key in ("helo", "mail_from", "rcpt_to"):
        value = payload[key]
        if not value.isascii() or any(c in value for c in "\r\n<> ") or not value:
            raise ValueError(f"payload.{key} is not a safe envelope value")
    if not payload["message"].isascii():
        raise ValueError("message must be ASCII")
    return payload


def dot_stuffed(message: str) -> bytes:
    """CRLF line endings, leading dots doubled, ending with CRLF (RFC 5321 §4.5.2). Bare CR and
    LF are normalised first, so the body can never contain an end-of-data sequence."""
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    stuffed = ["." + line if line.startswith(".") else line for line in lines]
    return ("\r\n".join(stuffed) + "\r\n").encode("ascii")


class SmtpConnection:
    """A minimal SMTP client over one socket. Every read and write is bounded by the deadline:
    the timeout is recomputed before each ``recv``, so a server that answers one byte at a time
    cannot stretch an operation past it."""

    def __init__(self, sock: "socket.socket", deadline: Deadline) -> None:
        self.sock = sock
        self.deadline = deadline
        self.buffer = b""

    def send(self, data: bytes) -> None:
        self.sock.settimeout(self.deadline.soft_remaining())
        self.sock.sendall(data)  # the timeout bounds the whole call (Python 3.5+)

    def _readline(self) -> bytes:
        while b"\n" not in self.buffer:
            if len(self.buffer) > MAX_REPLY_LINE_BYTES:
                raise _ProtocolError("reply line too long")
            self.sock.settimeout(self.deadline.soft_remaining())
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("connection closed by the server")
            self.buffer += chunk
        line, _, self.buffer = self.buffer.partition(b"\n")
        return line.rstrip(b"\r")

    def reply(self) -> tuple[int, list[str]]:
        lines: list[str] = []
        while True:
            line = self._readline()
            if len(line) < 3 or not line[:3].isdigit() or line[3:4] not in (b"", b" ", b"-"):
                raise _ProtocolError("malformed reply")
            lines.append(line[4:].decode("ascii", "replace"))
            if line[3:4] != b"-":
                return int(line[:3]), lines
            if len(lines) >= MAX_REPLY_LINES:
                raise _ProtocolError("reply too long")

    def command(self, name: str, line: str, expect: tuple[int, ...]) -> list[str]:
        """Send one command (``name`` is what progress reports; never its arguments)."""
        self.deadline.soft_remaining()
        emit("command_started", command=name)
        self.send(line.encode("ascii") + b"\r\n")
        code, lines = self.reply()
        if code not in expect:
            raise _RejectedError(name, code)
        return lines


def _extensions(ehlo_lines: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in ehlo_lines[1:]:
        keyword, _, params = line.strip().partition(" ")
        found[keyword.upper()] = params.upper()
    return found


def _tls_context() -> "ssl.SSLContext":
    context = ssl.create_default_context()  # certificate and host name verification on
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return context


def _connect(host: str, port: int, deadline: Deadline) -> "socket.socket":
    deadline.soft_remaining()
    emit("dns_started")
    # getaddrinfo has no timeout of its own: the kernel timer bounds it.
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    last_error: OSError | None = None
    for family, kind, proto, _canonical, address in addresses:
        timeout = deadline.soft_remaining()
        emit("connect_started")
        candidate = socket.socket(family, kind, proto)
        try:
            # Closing (or dying) resets the connection and discards unsent buffered data.
            candidate.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            candidate.settimeout(timeout)
            candidate.connect(address)
        except OSError as exc:
            candidate.close()
            last_error = exc
            continue
        return candidate
    raise last_error or ConnectionError("no address")


def _start_tls(sock: "socket.socket", host: str, deadline: Deadline) -> "socket.socket":
    timeout = deadline.soft_remaining()
    emit("tls_started")
    sock.settimeout(timeout)
    return _tls_context().wrap_socket(sock, server_hostname=host)


def _authenticate(
    smtp: SmtpConnection, extensions: dict[str, str], payload: dict[str, Any]
) -> None:
    username, password = payload["username"], payload["password"]
    mechanisms = extensions.get("AUTH", "").split()
    if "PLAIN" in mechanisms:
        secret = base64.b64encode(f"\0{username}\0{password}".encode()).decode("ascii")
        smtp.command("AUTH", f"AUTH PLAIN {secret}", (235,))
    elif "LOGIN" in mechanisms:
        smtp.command("AUTH", "AUTH LOGIN", (334,))
        smtp.command("AUTH", base64.b64encode(username.encode()).decode("ascii"), (334,))
        smtp.command("AUTH", base64.b64encode(password.encode()).decode("ascii"), (235,))
    else:
        raise _ProtocolError("no supported AUTH mechanism")


def converse(payload: dict[str, Any], deadline: Deadline) -> None:
    host, security = payload["host"], payload["security"]
    if payload["username"] and security == "none":
        # Backstop for the settings rule (core/config.py): credentials never travel without TLS,
        # so this is refused before any connection is made.
        raise _ProtocolError("credentials are never sent without TLS")
    sock = _connect(host, payload["port"], deadline)
    try:
        if security == "ssl":
            sock = _start_tls(sock, host, deadline)
        smtp = SmtpConnection(sock, deadline)
        deadline.soft_remaining()
        emit("command_started", command="greeting")
        code, _lines = smtp.reply()
        if code != 220:
            raise _RejectedError("greeting", code)
        extensions = _extensions(smtp.command("EHLO", f"EHLO {payload['helo']}", (250,)))
        if security == "starttls":
            if "STARTTLS" not in extensions:
                raise _ProtocolError("STARTTLS not offered")
            smtp.command("STARTTLS", "STARTTLS", (220,))
            if smtp.buffer:  # data sent before the handshake must not be trusted afterwards
                raise _ProtocolError("unexpected data after STARTTLS")
            smtp.sock = sock = _start_tls(sock, host, deadline)
            extensions = _extensions(smtp.command("EHLO", f"EHLO {payload['helo']}", (250,)))
        if payload["username"]:
            _authenticate(smtp, extensions, payload)
        smtp.command("MAIL", f"MAIL FROM:<{payload['mail_from']}>", (250,))
        smtp.command("RCPT", f"RCPT TO:<{payload['rcpt_to']}>", (250, 251))
        smtp.command("DATA", "DATA", (354,))
        deadline.soft_remaining()
        emit("body_started")
        smtp.send(dot_stuffed(payload["message"]))
        deadline.soft_remaining()
        # Recorded with the parent before the marker exists: if this write fails, the marker is
        # never sent and the server cannot accept the message.
        emit("terminator_started")
        smtp.send(b".\r\n")
        code, _lines = smtp.reply()
        emit("final_reply", code=code)
        with contextlib.suppress(Exception):  # the outcome is recorded; QUIT is a courtesy
            smtp.command("QUIT", "QUIT", (221,))
    finally:
        sock.close()


def _error_kind(exc: BaseException) -> str:
    if isinstance(exc, _SoftDeadlineError | TimeoutError):
        return "deadline"
    if isinstance(exc, ssl.SSLError | ssl.CertificateError):
        return "tls"
    if isinstance(exc, socket.gaierror):
        return "dns"
    if isinstance(exc, _ProtocolError):
        return "protocol"
    if isinstance(exc, OSError):
        return "connection"
    return "internal"


def run(deadline: Deadline, payload: dict[str, Any]) -> NoReturn:
    if not timer_still_armed():
        os._exit(EXIT_DEADLINE_UNAVAILABLE)
    try:
        converse(payload, deadline)
    except _RejectedError as exc:
        _report_and_exit("rejected", command=exc.command, code=exc.code)
    except BaseException as exc:
        _report_and_exit("error", kind=_error_kind(exc))
    _report_and_exit("done")


def _report_and_exit(stage: str, **fields: object) -> NoReturn:
    try:
        emit(stage, **fields)
    finally:
        os._exit(0)


def prepare() -> tuple[Deadline, dict[str, Any]]:
    try:
        deadline, report = arm(sys.argv)
        emit("armed", **report)
    except _DeadlinePassedError:
        os._exit(EXIT_DEADLINE_PASSED)
    except BaseException:
        os._exit(EXIT_DEADLINE_UNAVAILABLE)
    try:
        return deadline, read_payload()
    except BaseException:
        os._exit(EXIT_PAYLOAD_INVALID)


if __name__ == "__main__":
    _deadline, _payload = prepare()
    # Network-capable modules are imported only now, with the kernel timer armed.
    import base64
    import socket
    import ssl
    import struct

    run(_deadline, _payload)
