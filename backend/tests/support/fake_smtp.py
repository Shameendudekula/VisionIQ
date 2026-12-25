"""A scripted SMTP server for tests (stands in for an SMTP provider; Mailpit is gated by U3).

It records what it observes with ``time.monotonic()`` timestamps (system-wide, so comparable with
the child's progress times): connections, commands, the end-of-data marker, and how each
connection ended. These are secondary observations about the server side; the tests' primary
evidence is the child's own progress, exit status and process state.
"""

import base64
import contextlib
import socket
import ssl
import threading
import time
from dataclasses import dataclass, field

STALL = "stall"


@dataclass
class Script:
    greeting: str | None = "220 fake ESMTP"  # None: never greet (stall)
    reply_delay_s: float = 0.0  # before every reply
    drip_s: float | None = None  # send replies one byte at a time with this pause
    offer_starttls: bool = True
    # Bytes sent in the same write as the "220" STARTTLS reply, before any TLS handshake (a
    # command-injection attempt: a client must not treat them as protected replies).
    starttls_injection: bytes = b""
    tls_context: ssl.SSLContext | None = None  # STARTTLS handshake (None: reply 220, then stall)
    implicit_tls_stall: bool = False  # accept TCP, then never speak (client expects TLS)
    codes: dict[str, int | str] = field(default_factory=dict)  # command → code, or STALL
    username: str = ""
    password: str = ""


@dataclass
class Observed:
    connections: list[float] = field(default_factory=list)
    commands: list[tuple[float, str]] = field(default_factory=list)
    auth: list[str] = field(default_factory=list)
    data: bytearray = field(default_factory=bytearray)
    marker_at: float | None = None
    ended: list[tuple[float, str]] = field(default_factory=list)  # (time, closed|reset|timeout)
    messages: list[bytes] = field(default_factory=list)


class FakeSmtpServer:
    def __init__(self, script: Script | None = None) -> None:
        self.script = script or Script()
        self.observed = Observed()
        self._stop = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(16)
        self._listener.settimeout(0.1)
        self.port = self._listener.getsockname()[1]
        self.connected = threading.Event()
        self._threads: list[threading.Thread] = []
        accept = threading.Thread(target=self._accept_loop, daemon=True)
        accept.start()
        self._threads.append(accept)

    def __enter__(self) -> "FakeSmtpServer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=5)
        self._listener.close()

    # ── internals ─────────────────────────────────────────────

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.observed.connections.append(time.monotonic())
            self.connected.set()
            handler = threading.Thread(target=self._handle, args=(conn,), daemon=True)
            handler.start()
            self._threads.append(handler)

    def _handle(self, conn: socket.socket) -> None:
        conn.settimeout(0.1)
        session = _Session(self, conn)
        try:
            session.run()
        except _EndedError as ended:
            self.observed.ended.append((time.monotonic(), ended.how))
        except OSError:
            self.observed.ended.append((time.monotonic(), "reset"))
        finally:
            with contextlib.suppress(OSError):
                session.sock.close()


class _EndedError(Exception):
    def __init__(self, how: str) -> None:
        super().__init__(how)
        self.how = how


class _Session:
    def __init__(self, server: FakeSmtpServer, sock: socket.socket) -> None:
        self.server = server
        self.script = server.script
        self.sock: socket.socket = sock
        self.buffer = b""

    def recv(self) -> bytes:
        while not self.server._stop.is_set():
            try:
                chunk = self.sock.recv(65536)
            except TimeoutError:
                continue
            except ConnectionResetError:
                raise _EndedError("reset") from None
            if not chunk:
                raise _EndedError("closed")
            return chunk
        raise _EndedError("server_stopped")

    def readline(self) -> bytes:
        while b"\r\n" not in self.buffer:
            self.buffer += self.recv()
        line, _, self.buffer = self.buffer.partition(b"\r\n")
        return line

    def stall(self) -> None:
        """Say nothing more; observe how the client ends the connection."""
        while True:
            self.recv()

    def reply(self, text: str) -> None:
        if self.script.reply_delay_s:
            self._sleep(self.script.reply_delay_s)
        data = text.encode() + b"\r\n"
        if self.script.drip_s is None:
            self.sock.sendall(data)
            return
        for byte in data:
            self.sock.sendall(bytes([byte]))
            self._sleep(self.script.drip_s)

    def _sleep(self, seconds: float) -> None:
        if self.server._stop.wait(seconds):
            raise _EndedError("server_stopped")

    def code(self, command: str, default: int) -> int | None:
        value = self.script.codes.get(command, default)
        return None if value == STALL else int(value)

    def run(self) -> None:
        observed = self.server.observed
        greeting = self.script.greeting
        if self.script.implicit_tls_stall or greeting is None:
            self.stall()
            return  # pragma: no cover - stall() only ends by raising
        self.reply(greeting)
        while True:
            line = self.readline().decode("ascii", "replace")
            verb = line.split(" ", 1)[0].upper()
            observed.commands.append((time.monotonic(), verb))
            if verb == "EHLO":
                lines = ["250-fake"]
                if self.script.offer_starttls and not isinstance(self.sock, ssl.SSLSocket):
                    lines.append("250-STARTTLS")
                lines += ["250-AUTH PLAIN LOGIN", "250 SIZE 100000"]
                self._respond("EHLO", 250, "\r\n".join(lines))
            elif verb == "STARTTLS":
                if self.script.starttls_injection:
                    self.sock.sendall(b"220 go ahead\r\n" + self.script.starttls_injection)
                    self.stall()
                self._respond("STARTTLS", 220, "220 go ahead")
                context = self.script.tls_context
                if context is None:
                    self.stall()
                    return  # pragma: no cover - stall() only ends by raising
                self.sock.settimeout(5)
                self.sock = context.wrap_socket(self.sock, server_side=True)
                self.sock.settimeout(0.1)
            elif verb == "AUTH":
                _, _, rest = line.partition(" ")
                mechanism, _, initial = rest.partition(" ")
                observed.auth.append(mechanism.upper())
                if mechanism.upper() == "PLAIN":
                    decoded = base64.b64decode(initial).decode()
                    ok = decoded == f"\0{self.script.username}\0{self.script.password}"
                    self._respond("AUTH", 235 if ok else 535, None)
                else:
                    self._respond("AUTH", 504, None)
            elif verb in ("MAIL", "RCPT"):
                self._respond(verb, 250, None)
            elif verb == "DATA":
                if self._respond("DATA", 354, "354 end with <CRLF>.<CRLF>") != 354:
                    continue
                self._receive_data()
                self._respond("FINAL", 250, "250 queued as fake")
            elif verb == "QUIT":
                self._respond("QUIT", 221, None)
                raise _EndedError("quit")
            else:
                self.reply("502 not implemented")

    def _respond(self, command: str, default: int, text: str | None) -> int:
        """Reply with ``text`` (or a generic line) unless the script overrides the code or
        stalls this command."""
        code = self.code(command, default)
        if code is None:
            self.stall()
            raise AssertionError("unreachable")  # pragma: no cover - stall() never returns
        if code == default and text is not None:
            self.reply(text)
        else:
            self.reply(f"{code} {command.lower()} scripted")
        return code

    def _receive_data(self) -> None:
        observed = self.server.observed
        while b"\r\n.\r\n" not in self.buffer:
            self.buffer += self.recv()
        body, _, self.buffer = self.buffer.partition(b"\r\n.\r\n")
        observed.marker_at = time.monotonic()
        observed.data += body
        observed.messages.append(body + b"\r\n")
