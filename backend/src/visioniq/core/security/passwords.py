"""Argon2id password hashing (ADR-0006; parameters and benchmark in docs/security.md).

- Parameters are a reviewed constant (:data:`APPROVED_PARAMETERS`), never configuration, so a
  deployment cannot weaken them. Changing them requires a separate review and approval.
- Passwords are NFC-normalised (never trimmed) and limited to :data:`PASSWORD_MAX_BYTES` UTF-8
  bytes *after* normalisation; exactly those bytes are hashed.
- Hashing runs in a dedicated thread pool with a bounded number of slots per process
  (each Argon2 operation allocates ``memory_cost`` KiB). Hashing for new passwords may use at most
  half of the slots, so a registration flood cannot starve logins. Waiting for a slot is bounded;
  a timeout raises :class:`HashingCapacityError` (503) *before* any work starts.
- A slot is released only when its thread has actually finished — also when the awaiting request
  is cancelled — so cancelling requests can never push concurrent hashing above the cap.
- Whether work started is recorded by the hasher itself on a :class:`StartMarker`, immediately
  after the work has been submitted to a worker thread. No caller code runs in between, so a
  submitted attempt can never be reported as "not started" (rate-limit settlement relies on this).

Lifecycle: ``hasher = create_password_hasher(settings)``, then ``await hasher.start()`` during
application startup, before any login is accepted. ``start()`` computes, once and in a worker
thread, the dummy hash that unknown accounts are verified against; ``AuthAdmission`` refuses a
hasher that has not been started, and :meth:`PasswordHasher.verify_dummy` fails closed instead of
computing it lazily — so the first unknown-email login costs exactly one Argon2 verification, the
same as a wrong password for an existing account. ``close()`` at shutdown.
"""

import asyncio
import contextvars
import secrets
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, final

import argon2
from argon2 import Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from visioniq.core.config import Settings
from visioniq.core.errors import ServiceUnavailableError
from visioniq.core.logging import get_logger

logger = get_logger(__name__)

PASSWORD_MAX_BYTES: Final = 1024


@dataclass(frozen=True, slots=True)
class Argon2Parameters:
    time_cost: int
    memory_cost_kib: int
    parallelism: int
    salt_len: int
    hash_len: int


# RFC 9106 §4, second recommended option. Reviewed and approved for Phase 2.2; any change needs a
# separate review, a new benchmark and explicit approval (and fails test_passwords on purpose).
APPROVED_PARAMETERS: Final = Argon2Parameters(
    time_cost=3, memory_cost_kib=65_536, parallelism=4, salt_len=16, hash_len=32
)


class InvalidPasswordReason(StrEnum):
    EMPTY = "empty"
    TOO_LONG = "too_long"
    INVALID_CHARACTERS = "invalid_characters"


class InvalidPasswordError(ValueError):
    """The password cannot be hashed. The message never contains the password."""

    def __init__(self, reason: InvalidPasswordReason) -> None:
        self.reason = reason
        super().__init__(f"password rejected: {reason.value}")


@final
@dataclass(slots=True)
class StartMarker:
    """Records whether a hashing operation's work was handed to a worker thread.

    Set **only by the hasher**, by a plain attribute assignment immediately after successful
    submission — never via caller code, so nothing can raise in between. ``started`` stays False
    when the work never began: invalid password, no slot within the queue timeout, failed
    submission, or cancellation while waiting for a slot. Rate-limit settlement reads it.
    """

    started: bool = False


class HashingCapacityError(ServiceUnavailableError):
    """No hashing slot became free within the queue timeout. No hashing work was started."""


def prepare_password(password: str) -> bytes:
    """The exact bytes that are hashed: NFC-normalised UTF-8, whitespace preserved.

    NFC (not NFKC) so that composed and decomposed forms of the same character match while
    compatibility characters (``ﬁ`` vs ``fi``, full-width letters) stay distinct.
    """
    normalized = unicodedata.normalize("NFC", password)
    try:
        encoded = normalized.encode("utf-8")  # strict: lone surrogates are rejected
    except UnicodeEncodeError:
        raise InvalidPasswordError(InvalidPasswordReason.INVALID_CHARACTERS) from None
    if not encoded:
        raise InvalidPasswordError(InvalidPasswordReason.EMPTY)
    if len(encoded) > PASSWORD_MAX_BYTES:
        raise InvalidPasswordError(InvalidPasswordReason.TOO_LONG)
    return encoded


def _release_all(slots: list[asyncio.Semaphore]) -> None:
    for slot in reversed(slots):
        slot.release()
    slots.clear()


class PasswordHasher:
    def __init__(
        self,
        *,
        concurrency: int,
        queue_timeout_s: float,
        parameters: Argon2Parameters = APPROVED_PARAMETERS,
    ) -> None:
        if concurrency < 2:
            raise ValueError("concurrency must be at least 2 (registration may use only half)")
        self._parameters = parameters
        self._argon2 = argon2.PasswordHasher(
            time_cost=parameters.time_cost,
            memory_cost=parameters.memory_cost_kib,
            parallelism=parameters.parallelism,
            hash_len=parameters.hash_len,
            salt_len=parameters.salt_len,
            type=Type.ID,
        )
        self._queue_timeout_s = queue_timeout_s
        self._slots = asyncio.Semaphore(concurrency)
        self._new_hash_slots = asyncio.Semaphore(concurrency // 2)
        self._executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="argon2")
        # Hash of a random secret that is never stored or logged; set by start().
        self._dummy_hash: str | None = None

    @property
    def parameters(self) -> Argon2Parameters:
        return self._parameters

    async def hash(self, password: str, *, marker: StartMarker | None = None) -> str:
        """Hash a new password (registration, password change). Uses the restricted share."""
        prepared = prepare_password(password)
        return await self._run(
            lambda: self._argon2.hash(prepared),
            slots=(self._new_hash_slots, self._slots),
            marker=marker,
        )

    async def verify(
        self, password_hash: str, password: str, *, marker: StartMarker | None = None
    ) -> bool:
        """True if ``password`` matches. A password that cannot be prepared never matches and
        does no hashing work (``marker.started`` stays False)."""
        try:
            prepared = prepare_password(password)
        except InvalidPasswordError:
            return False
        return await self._run(
            lambda: self._verify_sync(password_hash, prepared),
            slots=(self._slots,),
            marker=marker,
        )

    @property
    def is_ready(self) -> bool:
        """True once :meth:`start` has prepared the dummy hash."""
        return self._dummy_hash is not None

    async def start(self) -> None:
        """Prepare for logins: compute the dummy hash once, in a worker thread (never on the event
        loop) and under the normal slot limit. Call during startup, before accepting logins.
        Idempotent; if cancelled or failed, the hasher stays not ready and may be started again."""
        if self._dummy_hash is not None:
            return
        secret = secrets.token_bytes(32)  # discarded after hashing; never stored or logged
        self._dummy_hash = await self._run(
            lambda: self._argon2.hash(secret), slots=(self._slots,), marker=None
        )

    async def verify_dummy(self, password: str, *, marker: StartMarker | None = None) -> bool:
        """Do the same work as :meth:`verify` against the dummy hash and return False, so an
        unknown email costs exactly one Argon2 verification, like a wrong password.

        Fails closed (RuntimeError, no work started) if :meth:`start` has not completed: computing
        the dummy hash here would make the first unknown-email login measurably slower."""
        dummy_hash = self._dummy_hash
        if dummy_hash is None:
            raise RuntimeError("PasswordHasher.start() must complete before logins are accepted")
        try:
            prepared = prepare_password(password)
        except InvalidPasswordError:
            return False
        await self._run(
            lambda: self._verify_sync(dummy_hash, prepared),
            slots=(self._slots,),
            marker=marker,
        )
        return False

    def needs_rehash(self, password_hash: str) -> bool:
        try:
            return self._argon2.check_needs_rehash(password_hash)
        except InvalidHashError:
            return True

    def close(self) -> None:
        """Wait for running hashes to finish and stop the worker threads."""
        self._executor.shutdown(wait=True)

    def _verify_sync(self, password_hash: str, prepared: bytes) -> bool:
        try:
            return self._argon2.verify(password_hash, prepared)
        except VerifyMismatchError:
            return False
        except (InvalidHashError, VerificationError):
            logger.error("password_hash_unverifiable")  # the stored hash itself is never logged
            return False

    async def _run[T](
        self,
        work: Callable[[], T],
        *,
        slots: tuple[asyncio.Semaphore, ...],
        marker: StartMarker | None,
    ) -> T:
        acquired: list[asyncio.Semaphore] = []
        try:
            async with asyncio.timeout(self._queue_timeout_s):
                for slot in slots:  # always in the same order: no deadlock between call types
                    await slot.acquire()
                    acquired.append(slot)
        except TimeoutError:
            _release_all(acquired)
            logger.warning("password_hashing_capacity_exhausted")
            raise HashingCapacityError from None
        except BaseException:
            _release_all(acquired)
            raise

        # Submit first. If submission fails, no work exists: return the slots and do not report
        # a start (so callers' rate-limit settlement treats the attempt as never started).
        try:
            context = contextvars.copy_context()  # keep request_id in worker-thread logs
            future = asyncio.get_running_loop().run_in_executor(self._executor, context.run, work)
        except BaseException:
            _release_all(acquired)
            raise

        def _on_thread_finished(finished: asyncio.Future[T]) -> None:
            _release_all(acquired)
            if not finished.cancelled():
                finished.exception()  # mark retrieved even if the awaiting task was cancelled

        # From here the slots belong to the submitted work and are returned only when its thread
        # finishes. The start is recorded right after submission with a plain attribute store:
        # no caller code and no await in between, so neither an exception nor a cancellation can
        # leave submitted work recorded as "not started".
        future.add_done_callback(_on_thread_finished)
        if marker is not None:
            marker.started = True
        # shield: cancelling the request must not detach the slot from the still-running thread.
        return await asyncio.shield(future)


def create_password_hasher(settings: Settings) -> PasswordHasher:
    """The application's hasher: always :data:`APPROVED_PARAMETERS`, in every environment.
    The caller must ``await hasher.start()`` before accepting logins (see the module docstring)."""
    return PasswordHasher(
        concurrency=settings.password_hash_concurrency,
        queue_timeout_s=settings.password_hash_queue_timeout_s,
    )
