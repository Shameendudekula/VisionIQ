import asyncio
import base64
import threading
import typing
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from argon2 import Type, extract_parameters

from tests.admission_support import RecordingArgon2
from tests.conftest import LogReader, make_production_settings, make_settings
from visioniq.core.security.passwords import (
    APPROVED_PARAMETERS,
    PASSWORD_MAX_BYTES,
    Argon2Parameters,
    HashingCapacityError,
    InvalidPasswordError,
    InvalidPasswordReason,
    PasswordHasher,
    StartMarker,
    create_password_hasher,
    prepare_password,
)

# Fast parameters for behaviour tests only. The application can never use them:
# create_password_hasher always passes APPROVED_PARAMETERS (tested below).
CHEAP = Argon2Parameters(time_cost=1, memory_cost_kib=8, parallelism=1, salt_len=16, hash_len=32)


@pytest.fixture
async def hasher() -> AsyncIterator[PasswordHasher]:
    instance = PasswordHasher(concurrency=4, queue_timeout_s=2, parameters=CHEAP)
    yield instance
    instance.close()


# ── Normalisation and limits ───────────────────────────────────


def test_composed_and_decomposed_forms_prepare_to_the_same_bytes() -> None:
    assert prepare_password("café") == prepare_password("café")
    assert prepare_password("한") == prepare_password("한")  # Hangul


@pytest.mark.parametrize(("a", "b"), [("\ufb01", "fi"), ("\uff21", "A")])
def test_compatibility_characters_stay_distinct(a: str, b: str) -> None:
    # NFC, not NFKC: the ligature and the full-width letter are different passwords.
    assert prepare_password(a) != prepare_password(b)


def test_whitespace_is_preserved() -> None:
    variants = [" secret", "secret ", "secret\n", "sec ret", "secret", "\tsecret"]

    assert len({prepare_password(v) for v in variants}) == len(variants)


def test_nul_is_an_ordinary_character() -> None:
    assert prepare_password("abc\x00") == b"abc\x00"


@pytest.mark.parametrize(
    ("password", "accepted"),
    [
        ("a" * PASSWORD_MAX_BYTES, True),
        ("a" * (PASSWORD_MAX_BYTES + 1), False),
        ("€" * 341, True),  # 1023 bytes
        ("€" * 342, False),  # 1026 bytes
        ("é" * 400, True),  # 1200 bytes as typed, 800 after NFC
        ("क़" * 200, False),  # 600 bytes as typed, 1200 after NFC (composition exclusion)
    ],
    ids=[
        "1024-ascii",
        "1025-ascii",
        "341-euro",
        "342-euro",
        "shrinks-under-nfc",
        "grows-under-nfc",
    ],
)
def test_limit_is_applied_to_utf8_bytes_after_normalisation(password: str, accepted: bool) -> None:
    if accepted:
        assert len(prepare_password(password)) <= PASSWORD_MAX_BYTES
    else:
        with pytest.raises(InvalidPasswordError) as error:
            prepare_password(password)
        assert error.value.reason is InvalidPasswordReason.TOO_LONG


def test_empty_password_is_rejected() -> None:
    with pytest.raises(InvalidPasswordError) as error:
        prepare_password("")
    assert error.value.reason is InvalidPasswordReason.EMPTY


def test_lone_surrogate_is_rejected_without_echoing_the_password() -> None:
    with pytest.raises(InvalidPasswordError) as error:
        prepare_password("secret\ud800value")

    assert error.value.reason is InvalidPasswordReason.INVALID_CHARACTERS
    assert "secret" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


# ── Verification behaviour (cheap parameters) ──────────────────


async def test_verify_matches_across_unicode_forms(hasher: PasswordHasher) -> None:
    stored = await hasher.hash("café au lait")

    assert await hasher.verify(stored, "café au lait")
    stored_decomposed = await hasher.hash("café au lait")
    assert await hasher.verify(stored_decomposed, "café au lait")


async def test_each_whitespace_variant_verifies_only_itself(hasher: PasswordHasher) -> None:
    variants = [" secret", "secret ", "secret\n", "sec ret", "secret"]
    hashes = {v: await hasher.hash(v) for v in variants}

    for stored_for, stored in hashes.items():
        for candidate in variants:
            assert await hasher.verify(stored, candidate) is (candidate == stored_for)


async def test_nul_and_compatibility_characters_are_significant(hasher: PasswordHasher) -> None:
    assert not await hasher.verify(await hasher.hash("abc\x00"), "abc")
    assert not await hasher.verify(await hasher.hash("ﬁsh"), "fish")


async def test_unpreparable_password_never_matches_and_starts_no_work(
    hasher: PasswordHasher,
) -> None:
    empty, too_long = StartMarker(), StartMarker()
    stored = await hasher.hash("valid password")

    assert not await hasher.verify(stored, "", marker=empty)
    assert not await hasher.verify(stored, "x" * 2000, marker=too_long)
    assert not empty.started
    assert not too_long.started


async def test_unverifiable_stored_hash_fails_closed_without_logging_it(
    hasher: PasswordHasher, json_logs: LogReader
) -> None:
    corrupt = "$argon2id$v=19$m=8,t=1,p=1$c2FsdHNhbHQ$not-a-real-hash-value"

    assert not await hasher.verify(corrupt, "anything")

    logs = json_logs()
    assert [entry["event"] for entry in logs] == ["password_hash_unverifiable"]
    assert "not-a-real-hash-value" not in str(logs)
    assert hasher.needs_rehash(corrupt)


async def test_dummy_verification_does_real_work_and_never_matches(
    hasher: PasswordHasher,
) -> None:
    await hasher.start()
    marker = StartMarker()

    assert not await hasher.verify_dummy("any password", marker=marker)
    assert marker.started


# ── Approved parameters ────────────────────────────────────────


def test_approved_parameters_are_pinned() -> None:
    # Changing these requires a separate review, a new benchmark and explicit approval.
    assert (
        Argon2Parameters(
            time_cost=3, memory_cost_kib=65_536, parallelism=4, salt_len=16, hash_len=32
        )
        == APPROVED_PARAMETERS
    )


async def test_generated_hash_encodes_exactly_the_approved_parameters() -> None:
    hasher = PasswordHasher(concurrency=2, queue_timeout_s=5)
    try:
        stored = await hasher.hash("correct horse battery staple")
        other = await hasher.hash("correct horse battery staple")
    finally:
        hasher.close()

    params = extract_parameters(stored)
    assert stored.startswith("$argon2id$v=19$m=65536,t=3,p=4$")
    assert (params.type, params.version) == (Type.ID, 19)
    assert (params.memory_cost, params.time_cost, params.parallelism) == (65_536, 3, 4)
    salt_b64, hash_b64 = stored.split("$")[4:6]
    assert len(base64.b64decode(salt_b64 + "==")) == 16
    assert len(base64.b64decode(hash_b64 + "==")) == 32
    assert stored != other  # random salt per hash
    assert not hasher.needs_rehash(stored)


@pytest.mark.parametrize(
    "changed",
    [
        {"time_cost": 2},
        {"memory_cost_kib": 32_768},
        {"parallelism": 2},
        {"salt_len": 8},
        {"hash_len": 16},
    ],
    ids=["time", "memory", "parallelism", "salt", "hash"],
)
async def test_any_parameter_change_requires_a_rehash(changed: dict[str, int]) -> None:
    fields = {
        "time_cost": APPROVED_PARAMETERS.time_cost,
        "memory_cost_kib": APPROVED_PARAMETERS.memory_cost_kib,
        "parallelism": APPROVED_PARAMETERS.parallelism,
        "salt_len": APPROVED_PARAMETERS.salt_len,
        "hash_len": APPROVED_PARAMETERS.hash_len,
    }
    other = PasswordHasher(
        concurrency=2, queue_timeout_s=5, parameters=Argon2Parameters(**{**fields, **changed})
    )
    approved = PasswordHasher(concurrency=2, queue_timeout_s=5)
    try:
        stored = await other.hash("password")
    finally:
        other.close()
        approved.close()

    assert approved.needs_rehash(stored)


@pytest.mark.parametrize("production", [False, True])
def test_the_application_hasher_always_uses_the_approved_parameters(
    tmp_path: Path, production: bool
) -> None:
    settings = make_production_settings(tmp_path) if production else make_settings(tmp_path)
    hasher = create_password_hasher(settings)
    hasher.close()

    assert hasher.parameters == APPROVED_PARAMETERS


async def test_hashing_does_not_block_the_event_loop() -> None:
    hasher = PasswordHasher(concurrency=2, queue_timeout_s=5)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.001)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        await hasher.hash("approved-cost password")
    finally:
        task.cancel()
        hasher.close()

    assert ticks >= 3


# ── Slots, queue timeout and cancellation ──────────────────────


class BlockingArgon2:
    """Stands in for argon2.PasswordHasher: each call blocks its worker thread until released."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.running = 0
        self.max_running = 0
        self.finished = 0

    def _work(self) -> None:
        with self.lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.release.wait(timeout=10)
        with self.lock:
            self.running -= 1
            self.finished += 1

    def hash(self, password: bytes) -> str:
        self._work()
        return "$argon2id$v=19$m=8,t=1,p=1$fake$fake"

    def verify(self, password_hash: str, password: bytes) -> bool:
        self._work()
        return True

    def check_needs_rehash(self, password_hash: str) -> bool:
        return False


async def _wait_until(condition: object, timeout_s: float = 2.0) -> None:
    assert callable(condition)
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110 - polls state changed by worker threads
            await asyncio.sleep(0.005)


@pytest.fixture
def blocking(monkeypatch: pytest.MonkeyPatch, hasher: PasswordHasher) -> BlockingArgon2:
    fake = BlockingArgon2()
    monkeypatch.setattr(hasher, "_argon2", fake)
    return fake


async def test_new_password_hashing_uses_at_most_half_of_the_slots(
    hasher: PasswordHasher, blocking: BlockingArgon2
) -> None:
    hashes = [asyncio.create_task(hasher.hash("pw")) for _ in range(4)]
    await _wait_until(lambda: blocking.running == 2)
    await asyncio.sleep(0.05)
    assert blocking.running == 2  # registration share is full

    verifies = [asyncio.create_task(hasher.verify("h", "pw")) for _ in range(2)]
    await _wait_until(lambda: blocking.running == 4)  # logins still get the other half

    blocking.release.set()
    await asyncio.gather(*hashes, *verifies)
    assert blocking.max_running == 4


async def test_queue_timeout_raises_before_any_work_starts(
    blocking: BlockingArgon2, monkeypatch: pytest.MonkeyPatch, hasher: PasswordHasher
) -> None:
    monkeypatch.setattr(hasher, "_queue_timeout_s", 0.1)
    holders = [asyncio.create_task(hasher.verify("h", "pw")) for _ in range(4)]
    await _wait_until(lambda: blocking.running == 4)
    marker = StartMarker()

    with pytest.raises(HashingCapacityError):
        await hasher.verify("h", "pw", marker=marker)

    assert not marker.started
    blocking.release.set()
    await asyncio.gather(*holders)


async def test_cancelled_request_keeps_its_slot_until_the_thread_finishes(
    blocking: BlockingArgon2, monkeypatch: pytest.MonkeyPatch, hasher: PasswordHasher
) -> None:
    monkeypatch.setattr(hasher, "_queue_timeout_s", 0.1)
    first = asyncio.create_task(hasher.hash("pw"))
    second = asyncio.create_task(hasher.hash("pw"))
    await _wait_until(lambda: blocking.running == 2)

    first.cancel()
    second.cancel()
    await asyncio.gather(first, second, return_exceptions=True)
    assert first.cancelled()
    assert second.cancelled()

    # The threads are still running, so their slots are still taken: no new hash may start.
    assert blocking.running == 2
    with pytest.raises(HashingCapacityError):
        await hasher.hash("pw")

    blocking.release.set()
    await _wait_until(lambda: blocking.finished == 2)
    monkeypatch.setattr(hasher, "_queue_timeout_s", 2)
    assert await hasher.hash("pw")  # slots were returned when the threads finished


async def test_cancellation_while_waiting_for_a_slot_never_starts_work(
    blocking: BlockingArgon2, hasher: PasswordHasher
) -> None:
    holders = [asyncio.create_task(hasher.verify("h", "pw")) for _ in range(4)]
    await _wait_until(lambda: blocking.running == 4)
    marker = StartMarker()
    waiting = asyncio.create_task(hasher.verify("h", "pw", marker=marker))
    await asyncio.sleep(0.05)

    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)

    assert not marker.started
    blocking.release.set()
    await asyncio.gather(*holders)
    assert blocking.finished == 4
    assert await hasher.verify("h", "pw")  # no slot leaked


async def test_start_is_recorded_right_after_the_work_is_submitted(
    hasher: PasswordHasher, blocking: BlockingArgon2
) -> None:
    marker = StartMarker()

    task = asyncio.create_task(hasher.verify("h", "pw", marker=marker))
    await _wait_until(lambda: blocking.running == 1)

    # Recorded while the submitted work is still running, not deferred until it finishes.
    assert marker.started
    blocking.release.set()
    assert await task
    assert marker.started


async def test_cancellation_after_submission_stays_recorded_as_started(
    hasher: PasswordHasher, blocking: BlockingArgon2, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hasher, "_queue_timeout_s", 0.1)
    markers = [StartMarker(), StartMarker()]
    tasks = [asyncio.create_task(hasher.hash("pw", marker=m)) for m in markers]
    await _wait_until(lambda: blocking.running == 2)

    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    # Submitted work counts as started even though its request was cancelled...
    assert all(marker.started for marker in markers)
    with pytest.raises(HashingCapacityError):  # ...and keeps its slots until the threads finish.
        await hasher.hash("pw")
    blocking.release.set()
    await _wait_until(lambda: blocking.finished == 2)


def test_only_the_hasher_records_a_start() -> None:
    # The contract: callers pass a final, slots-only marker; no caller-supplied code runs between
    # submitting work and recording that it started, so nothing can raise in between.
    assert getattr(StartMarker, "__final__", False) is True
    assert StartMarker.__slots__ == ("started",)
    for method in (PasswordHasher.hash, PasswordHasher.verify, PasswordHasher.verify_dummy):
        hints = typing.get_type_hints(method)
        assert hints["marker"] == StartMarker | None
        assert all("Callable" not in str(hint) for hint in hints.values())  # no callbacks


class _RejectingExecutor:
    """An executor whose submission fails (e.g. a thread pool that has been shut down)."""

    def __init__(self) -> None:
        self.submissions = 0

    def submit(self, *args: object, **kwargs: object) -> object:
        self.submissions += 1
        raise RuntimeError("executor rejected the work")


async def test_failed_submission_reports_no_start_and_returns_every_slot(
    hasher: PasswordHasher, blocking: BlockingArgon2, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_executor = hasher._executor
    rejecting = _RejectingExecutor()
    monkeypatch.setattr(hasher, "_executor", rejecting)
    monkeypatch.setattr(hasher, "_queue_timeout_s", 0.2)  # a leaked slot would time out below
    markers: list[StartMarker] = []

    for _ in range(6):  # more than the 4 slots and the 2-slot share for new hashes
        markers += [StartMarker(), StartMarker()]
        with pytest.raises(RuntimeError, match="executor rejected the work"):
            await hasher.hash("pw", marker=markers[-2])
        with pytest.raises(RuntimeError, match="executor rejected the work"):
            await hasher.verify("h", "pw", marker=markers[-1])

    assert rejecting.submissions == 12  # each call really reached submission
    assert not any(m.started for m in markers)  # no work was submitted, so no start recorded
    monkeypatch.setattr(hasher, "_executor", real_executor)
    # Every slot came back: the full new-hash share and the rest of the pool start at once.
    hashes = [asyncio.create_task(hasher.hash("pw")) for _ in range(2)]
    verifies = [asyncio.create_task(hasher.verify("h", "pw")) for _ in range(2)]
    await _wait_until(lambda: blocking.running == 4)
    blocking.release.set()
    await asyncio.gather(*hashes, *verifies)


def test_concurrency_below_two_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        PasswordHasher(concurrency=1, queue_timeout_s=1, parameters=CHEAP)


async def test_dummy_verification_of_an_unusable_password_does_no_work(
    hasher: PasswordHasher,
) -> None:
    await hasher.start()
    marker = StartMarker()

    assert not await hasher.verify_dummy("", marker=marker)
    assert not marker.started


def test_garbage_hashes_always_need_rehashing(hasher: PasswordHasher) -> None:
    assert hasher.needs_rehash("not a hash at all")


# ── Dummy-hash lifecycle (no cold-start timing difference) ─────


@pytest.fixture
def recording(hasher: PasswordHasher, monkeypatch: pytest.MonkeyPatch) -> RecordingArgon2:
    spy = RecordingArgon2(hasher._argon2)
    monkeypatch.setattr(hasher, "_argon2", spy)
    return spy


async def test_unknown_accounts_cannot_be_verified_before_start(
    hasher: PasswordHasher, recording: RecordingArgon2
) -> None:
    marker = StartMarker()

    assert not hasher.is_ready
    with pytest.raises(RuntimeError, match=r"start\(\) must complete"):
        await hasher.verify_dummy("any password", marker=marker)

    assert not marker.started  # fails closed: no work submitted
    assert recording.calls == []  # and no lazy dummy hash


async def test_start_prepares_the_dummy_hash_once_in_a_worker_thread(
    hasher: PasswordHasher, recording: RecordingArgon2
) -> None:
    loop_thread = threading.current_thread().name

    await hasher.start()
    await hasher.start()  # idempotent

    assert hasher.is_ready
    assert [kind for kind, _ in recording.calls] == ["hash"]
    assert recording.calls[0][1] != loop_thread  # never Argon2 work on the event loop
    assert recording.calls[0][1].startswith("argon2")


async def test_unknown_email_costs_exactly_one_verification_from_the_first_attempt(
    hasher: PasswordHasher, recording: RecordingArgon2
) -> None:
    stored = await hasher.hash("existing account password")
    await hasher.start()
    recording.calls.clear()

    await hasher.verify_dummy("guess for an unknown email")  # the very first unknown-email check
    unknown_email = [kind for kind, _ in recording.calls]
    recording.calls.clear()
    await hasher.verify(stored, "wrong guess for a known email")
    wrong_password = [kind for kind, _ in recording.calls]

    assert unknown_email == wrong_password == ["verify"]  # no extra hash on a cold start


async def test_cancelled_start_leaves_the_hasher_not_ready_and_can_be_retried(
    hasher: PasswordHasher, blocking: BlockingArgon2
) -> None:
    task = asyncio.create_task(hasher.start())
    await _wait_until(lambda: blocking.running == 1)

    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert not hasher.is_ready
    blocking.release.set()
    await _wait_until(lambda: blocking.finished == 1)
    await hasher.start()
    assert hasher.is_ready


async def test_the_dummy_hash_uses_the_approved_parameters_and_is_never_logged(
    json_logs: LogReader,
) -> None:
    hasher = PasswordHasher(concurrency=2, queue_timeout_s=5)
    try:
        await hasher.start()
        dummy_hash = hasher._dummy_hash
        assert dummy_hash is not None
        assert not await hasher.verify_dummy("guess")
    finally:
        hasher.close()

    params = extract_parameters(dummy_hash)
    assert (params.type, params.memory_cost, params.time_cost, params.parallelism) == (
        Type.ID,
        APPROVED_PARAMETERS.memory_cost_kib,
        APPROVED_PARAMETERS.time_cost,
        APPROVED_PARAMETERS.parallelism,
    )
    rendered = str(json_logs())
    assert dummy_hash not in rendered
    assert "$argon2id$" not in rendered
