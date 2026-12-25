"""The worker side of analysis jobs (B9; ADR-0013, decisions 4-9), against visioniq_test.

Covers: the happy path; exactly-once execution under redelivery and concurrent duplicate
messages; cancellation in every phase; each time mechanism on its own (the deadline checkpoint,
the watchdog's timeout while a stage blocks, discarded late results); every failure reason; the
atomic, duplicate-proof final write, including ambiguous commits; and the claim token.
"""

import threading
import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from tests import media_support as ms
from tests.analysis_support import (
    EXPECTED_AT_DEFAULT,
    Script,
    World,
    create_world,
    make_runner,
    wait_for,
)
from visioniq.ml.errors import InferenceError
from visioniq.modules.analysis import statements
from visioniq.modules.analysis.states import JobStatus

pytestmark = pytest.mark.integration


def status_of(world: World, job_id: uuid.UUID) -> tuple[str, str | None]:
    job = world.job(job_id)
    assert job is not None
    return job.status, job.error_code


def request_cancel(world: World, job_id: uuid.UUID) -> None:
    """What the API does for a running job."""
    with world.sessions.begin() as session:
        session.execute(statements.transition(job_id, [JobStatus.RUNNING], JobStatus.CANCELLING))


# ── the happy path and exactly once ──────────────────────────


def test_a_queued_job_runs_and_stores_its_detections(world: World) -> None:
    job_id = world.insert_job()

    outcome = make_runner(world).run(job_id)

    assert outcome == "succeeded"
    job = world.job(job_id)
    assert job is not None
    assert (job.status, job.error_code, job.device) == ("succeeded", None, "cpu")
    assert job.started_at is not None
    assert job.finished_at is not None
    assert job.heartbeat_at is not None
    assert job.claim_token is not None
    assert job.deadline_at is not None
    assert (job.deadline_at - job.started_at).total_seconds() == 60
    assert job.summary == {
        "detections": 2,
        "classes": {"car": 1, "person": 1},
        "image": {"width": 120, "height": 80},
    }
    assert job.timings is not None
    assert set(job.timings) == {
        "decode_ms",
        "preprocess_ms",
        "inference_ms",
        "postprocess_ms",
        "total_ms",
    }
    rows = world.detections(job_id)
    assert [(r.ordinal, r.class_name, round(r.confidence, 2)) for r in rows] == [
        (ordinal, name, score) for ordinal, (name, score) in enumerate(EXPECTED_AT_DEFAULT)
    ]
    person = rows[0]
    assert (person.x1, person.y1, person.x2, person.y2) == pytest.approx((12, 8, 60, 48))


def test_a_redelivered_message_does_nothing(world: World) -> None:
    job_id = world.insert_job()
    script = Script()
    runner = make_runner(world, script)

    assert runner.run(job_id) == "succeeded"
    assert runner.run(job_id) == "not_claimed"

    assert len(script.calls) == 1
    assert len(world.detections(job_id)) == 2


def test_concurrent_duplicate_messages_run_the_job_once(world: World) -> None:
    job_id = world.insert_job()
    script = Script(delay_s=0.3)
    runners = [make_runner(world, script) for _ in range(4)]
    outcomes: list[str] = []

    threads = [threading.Thread(target=lambda r=r: outcomes.append(r.run(job_id))) for r in runners]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["not_claimed", "not_claimed", "not_claimed", "succeeded"]
    assert len(script.calls) == 1
    assert len(world.detections(job_id)) == 2


def test_an_unknown_job_id_does_nothing(world: World) -> None:
    assert make_runner(world).run(uuid.uuid4()) == "not_claimed"


# ── cancellation ──────────────────────────────────────────────


def test_a_job_cancelled_while_queued_never_runs(world: World) -> None:
    job_id = world.insert_job()
    with world.sessions.begin() as session:
        session.execute(statements.transition(job_id, [JobStatus.QUEUED], JobStatus.CANCELLED))
    script = Script()

    assert make_runner(world, script).run(job_id) == "not_claimed"
    assert script.calls == []
    assert status_of(world, job_id) == ("cancelled", None)


def test_cancellation_while_running_stops_at_the_next_stage_boundary(world: World) -> None:
    job_id = world.insert_job()
    script = Script(block=threading.Event())
    outcome: list[str] = []
    worker = threading.Thread(target=lambda: outcome.append(make_runner(world, script).run(job_id)))
    worker.start()
    assert script.entered.wait(10)

    request_cancel(world, job_id)
    assert status_of(world, job_id) == ("cancelling", None)
    script.block.set()  # type: ignore[union-attr]
    worker.join(10)

    assert outcome == ["cancelled"]
    assert status_of(world, job_id) == ("cancelled", None)
    assert world.detections(job_id) == []


def test_cancelling_never_becomes_succeeded(world: World) -> None:
    """The request arrives after the last checkpoint: the final compare-and-set requires
    ``running``, so the results are discarded and the job is cancelled."""
    job_id = world.insert_job()
    script = Script(hook=lambda: request_cancel(world, job_id))
    runner = make_runner(world, script)
    real_checkpoint = runner._checkpoint
    calls = 0

    def checkpoint_skipping_the_last(job: Any) -> None:
        nonlocal calls
        calls += 1
        if calls < 4:  # the checkpoint after prediction would otherwise see the request
            real_checkpoint(job)

    runner._checkpoint = checkpoint_skipping_the_last  # type: ignore[method-assign]
    assert runner.run(job_id) == "cancelled"
    assert status_of(world, job_id) == ("cancelled", None)
    assert world.detections(job_id) == []


# ── time mechanisms (each on its own) ─────────────────────────


def test_the_deadline_is_checked_between_stages(world: World) -> None:
    job_id = world.insert_job()
    script = Script(delay_s=1.3)  # the stage itself overruns the 1 s deadline, then returns

    # The watchdog is off: only the checkpoint after the stage can record the timeout.
    outcome = make_runner(world, script, deadline_s=1, watchdog=False).run(job_id)

    assert outcome == "timeout"
    assert status_of(world, job_id) == ("failed", "timeout")
    assert world.detections(job_id) == []


def test_the_watchdog_records_a_timeout_while_a_stage_blocks_and_late_results_are_discarded(
    world: World,
) -> None:
    job_id = world.insert_job()
    script = Script(block=threading.Event())
    outcome: list[str] = []
    runner = make_runner(world, script, deadline_s=1, heartbeat_interval_s=0.2)
    worker = threading.Thread(target=lambda: outcome.append(runner.run(job_id)))
    worker.start()
    assert script.entered.wait(10)

    # The stage is still blocked: only the watchdog can record the timeout.
    assert wait_for(lambda: status_of(world, job_id) == ("failed", "timeout"), timeout_s=5)
    assert worker.is_alive()

    script.block.set()  # type: ignore[union-attr]
    worker.join(10)
    assert outcome[0] in ("lost", "timeout", "discarded")
    assert status_of(world, job_id) == ("failed", "timeout")
    assert world.detections(job_id) == []


def test_the_watchdog_keeps_the_heartbeat_fresh_while_a_stage_runs(world: World) -> None:
    job_id = world.insert_job()
    script = Script(block=threading.Event())
    worker = threading.Thread(
        target=lambda: make_runner(world, script, heartbeat_interval_s=0.2).run(job_id)
    )
    worker.start()
    assert script.entered.wait(10)
    job = world.job(job_id)
    assert job is not None
    first = job.heartbeat_at

    assert wait_for(lambda: (j := world.job(job_id)) is not None and j.heartbeat_at != first)
    script.block.set()  # type: ignore[union-attr]
    worker.join(10)
    assert status_of(world, job_id) == ("succeeded", None)


def test_a_cancelling_job_past_its_deadline_is_cancelled(world: World) -> None:
    job_id = world.insert_job()
    script = Script(block=threading.Event())
    worker = threading.Thread(
        target=lambda: make_runner(world, script, deadline_s=1, heartbeat_interval_s=0.2).run(
            job_id
        )
    )
    worker.start()
    assert script.entered.wait(10)
    request_cancel(world, job_id)

    assert wait_for(lambda: status_of(world, job_id) == ("cancelled", None), timeout_s=5)
    script.block.set()  # type: ignore[union-attr]
    worker.join(10)
    assert status_of(world, job_id) == ("cancelled", None)


# ── failures are recorded; the worker never crashes ──────────


def test_a_missing_stored_file_is_media_unavailable(world: World) -> None:
    job_id = world.insert_job()
    for path in world.root.rglob("original.png"):
        path.unlink()

    assert make_runner(world).run(job_id) == "failed:media_unavailable"
    assert status_of(world, job_id) == ("failed", "media_unavailable")


def test_a_corrupt_stored_file_is_decode_failed(tmp_path: Any, clean_database: None) -> None:
    broken = create_world(tmp_path, image=ms.png(size=(120, 80))[:300])
    try:
        job_id = broken.insert_job()
        assert make_runner(broken).run(job_id) == "failed:decode_failed"
        assert status_of(broken, job_id) == ("failed", "decode_failed")
    finally:
        broken.engine.dispose()


def test_a_model_that_is_not_enabled_is_model_unavailable(world: World) -> None:
    job_id = world.insert_job(model_key="detect-rfdetr-nano-coco")  # not in jobs before B10

    assert make_runner(world).run(job_id) == "failed:model_unavailable"
    assert status_of(world, job_id) == ("failed", "model_unavailable")


@pytest.mark.parametrize(
    "error", [RuntimeError("boom"), InferenceError("detect-fake-v1", "x"), MemoryError()]
)
def test_a_detector_failure_is_inference_failed(world: World, error: BaseException) -> None:
    job_id = world.insert_job()

    assert make_runner(world, Script(error=error)).run(job_id) == "failed:inference_failed"
    assert status_of(world, job_id) == ("failed", "inference_failed")
    assert world.detections(job_id) == []


def test_invalid_stored_parameters_are_refused_by_the_worker(world: World) -> None:
    job_id = world.insert_job(params={"confidence": 7})

    assert make_runner(world).run(job_id) == "failed:inference_failed"


def test_a_job_whose_media_is_deleted_mid_run_is_dropped(world: World) -> None:
    job_id = world.insert_job()

    def delete_media() -> None:
        world.sql("DELETE FROM media_assets WHERE id = :m", m=world.media_id)

    script = Script(hook=delete_media)

    assert make_runner(world, script).run(job_id) in ("lost", "discarded")
    assert world.job(job_id) is None  # deleted with its media (ON DELETE CASCADE)


# ── the final write: atomic, never duplicated ─────────────────


def _patch_commit(
    monkeypatch: pytest.MonkeyPatch, *, apply_first: bool, times: int = 1
) -> list[int]:
    """Make the next ``times`` commits of a transaction that inserted detections fail as a lost
    connection would, either before (``apply_first=False``) or after the commit applied."""
    real_commit = Session.commit
    failures: list[int] = []

    def commit(self: Session) -> None:
        inserted = any(
            "detections" in str(statement) for statement in self.info.get("statements", [])
        )
        if inserted and len(failures) < times:
            failures.append(1)
            if apply_first:
                real_commit(self)
            else:
                self.rollback()
            raise OperationalError("COMMIT", {}, Exception("connection lost"))
        real_commit(self)

    real_execute = Session.execute

    def execute(self: Session, statement: Any, *args: Any, **kwargs: Any) -> Any:
        self.info.setdefault("statements", []).append(statement)
        return real_execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", execute)
    monkeypatch.setattr(Session, "commit", commit)
    return failures


def test_an_ambiguous_commit_that_did_not_apply_is_retried_once(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = world.insert_job()
    failures = _patch_commit(monkeypatch, apply_first=False)

    assert make_runner(world).run(job_id) == "succeeded"
    assert failures == [1]
    assert status_of(world, job_id) == ("succeeded", None)
    assert [d.ordinal for d in world.detections(job_id)] == [0, 1]


def test_an_ambiguous_commit_that_applied_is_not_written_twice(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = world.insert_job()
    failures = _patch_commit(monkeypatch, apply_first=True)

    assert make_runner(world).run(job_id) == "succeeded"
    assert failures == [1]
    assert [d.ordinal for d in world.detections(job_id)] == [0, 1]  # no duplicates


def test_two_ambiguous_commits_leave_the_job_to_the_watchdog(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = world.insert_job()
    _patch_commit(monkeypatch, apply_first=False, times=2)

    assert make_runner(world).run(job_id) == "finish_failed"
    assert status_of(world, job_id) == ("running", None)  # recorded later: timeout or worker_lost
    assert world.detections(job_id) == []


def test_the_database_refuses_duplicate_detections(world: World) -> None:
    job_id = world.insert_job()
    make_runner(world).run(job_id)

    with pytest.raises(IntegrityError, match="uq_detections_job_id_ordinal"):
        world.sql(
            "INSERT INTO detections (job_id, ordinal, class_id, class_name, confidence, x1, y1, "
            "x2, y2) VALUES (:j, 0, 1, 'person', 0.9, 0, 0, 1, 1)",
            j=job_id,
        )


def test_only_the_claiming_worker_can_finish_a_job(world: World) -> None:
    job_id = world.insert_job()
    script = Script(block=threading.Event())
    worker = threading.Thread(target=lambda: make_runner(world, script).run(job_id))
    worker.start()
    assert script.entered.wait(10)

    with world.sessions.begin() as session:
        stranger = session.execute(
            statements.succeed(job_id, claim_token=uuid.uuid4(), timings={}, summary={})
        ).first()
    assert stranger is None

    script.block.set()  # type: ignore[union-attr]
    worker.join(10)
    assert status_of(world, job_id) == ("succeeded", None)


def test_an_ambiguous_claim_is_resolved_by_reading_the_token_back(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = world.insert_job()
    real_commit = Session.commit
    calls = 0

    def commit(self: Session) -> None:
        nonlocal calls
        calls += 1
        real_commit(self)
        if calls == 1:  # the claim's commit applies, but the client never hears back
            raise OperationalError("COMMIT", {}, Exception("connection lost"))

    monkeypatch.setattr(Session, "commit", commit)
    assert make_runner(world).run(job_id) == "succeeded"
    assert len(world.detections(job_id)) == 2


def test_statements_refuse_transitions_the_machine_does_not_allow() -> None:
    job_id = uuid.uuid4()
    for expected, target in [
        ([JobStatus.SUCCEEDED], JobStatus.RUNNING),
        ([JobStatus.CANCELLING], JobStatus.SUCCEEDED),
        ([JobStatus.QUEUED], JobStatus.SUCCEEDED),
        ([JobStatus.FAILED], JobStatus.CANCELLED),
    ]:
        with pytest.raises(ValueError, match="not an allowed transition"):
            statements.transition(job_id, expected, target)
    with pytest.raises(ValueError, match="error code"):
        statements.transition(job_id, [JobStatus.RUNNING], JobStatus.FAILED)


def test_check_constraints_back_the_state_machine(world: World) -> None:
    job_id = world.insert_job()
    for statement in (
        "UPDATE analysis_jobs SET status = 'failed' WHERE id = :j",  # no error code
        "UPDATE analysis_jobs SET status = 'succeeded' WHERE id = :j",  # no finish time
        "UPDATE analysis_jobs SET error_code = 'timeout' WHERE id = :j",  # error without failure
        "UPDATE analysis_jobs SET status = 'exploded' WHERE id = :j",
    ):
        with pytest.raises(IntegrityError):
            world.sql(statement, j=job_id)
    with world.engine.connect() as connection:
        assert (
            connection.scalar(text("SELECT status FROM analysis_jobs WHERE id = :j"), {"j": job_id})
            == "queued"
        )
