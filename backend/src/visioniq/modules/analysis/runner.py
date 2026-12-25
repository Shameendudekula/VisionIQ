"""Running one job in a worker process (ADR-0013, decisions 5-9). Synchronous: Celery tasks are.

1. **Claim:** ``queued`` -> ``running`` with a fresh ``claim_token``. No row matched: the job was
   already claimed, cancelled or reaped, so the task does nothing and a redelivered message never
   runs a job twice. If the claim's commit fails ambiguously, the row is read back: the job runs
   only if it carries this worker's token.
2. **Watchdog** (decision 6a), a thread with **its own database sessions**: a heartbeat every
   :data:`HEARTBEAT_INTERVAL_S`, and at the deadline (judged by the database clock) ``running`` ->
   ``failed`` (``timeout``) or ``cancelling`` -> ``cancelled``. It changes recorded state only; it
   cannot interrupt a stage.
3. **Stages:** read the stored image, decode it under the pixel limit with the EXIF orientation
   applied, get the model from the per-process :class:`~visioniq.ml.manager.ModelManager`,
   predict. Between stages a **checkpoint** stops the job if its deadline passed, if cancellation
   was requested (then ``cancelling`` -> ``cancelled``), or if it is no longer this worker's
   running job (timed out, reaped, deleted).
4. **Final write**, one transaction: the ``running`` -> ``succeeded`` compare-and-set first (it
   holds the row lock), then the detections. If the compare-and-set matches nothing, everything
   is rolled back and the results are discarded. ``UNIQUE (job_id, ordinal)`` makes duplicate
   detections impossible. **An ambiguous commit is never retried blindly:** the job is read back
   in a fresh session; ``succeeded`` means the commit applied; ``running`` with this token means
   it did not, and the same compare-and-set transaction is retried once.
5. **Failures** are recorded with their reason (``running`` -> ``failed``). There is **no
   automatic re-run** of a job that started (decision 9; owner decision B): a user re-run is a new
   job.

Bounded retries apply only to safe database steps: compare-and-set writes and reads.
"""

import io
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final

from PIL import Image, ImageOps
from sqlalchemy import func, insert, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from visioniq.core.logging import get_logger
from visioniq.ml.devices import Device
from visioniq.ml.errors import ModelError
from visioniq.ml.manager import ModelManager
from visioniq.ml.types import DetectionOutput, InferenceParams
from visioniq.modules.analysis import statements
from visioniq.modules.analysis.models import AnalysisJob, Detection
from visioniq.modules.analysis.states import JobError, JobStatus
from visioniq.modules.media.images import detect_format
from visioniq.modules.media.models import MediaAsset
from visioniq.storage.base import StorageBackend, StorageError
from visioniq.storage.keys import InvalidStorageKeyError, StorageKey

logger = get_logger(__name__)

HEARTBEAT_INTERVAL_S: Final = 15.0  # owner decision B9 A
DATABASE_ATTEMPTS: Final = 3  # safe database steps only
_RETRY_PAUSE_S: Final = 0.2


@dataclass(frozen=True, slots=True)
class ClaimedJob:
    id: uuid.UUID
    workspace_id: uuid.UUID
    media_asset_id: uuid.UUID
    model_key: str
    params: dict[str, Any]
    token: uuid.UUID
    deadline_monotonic: float  # this process's monotonic clock at the deadline


class _JobFailedError(Exception):
    def __init__(self, error: JobError, reason: str) -> None:
        self.error, self.reason = error, reason
        super().__init__(reason)


class _JobStoppedError(Exception):
    """The job ended outside this worker's control; ``outcome`` says how."""

    def __init__(self, outcome: str) -> None:
        self.outcome = outcome
        super().__init__(outcome)


def _retry[T](step: Callable[[], T], *, attempts: int = DATABASE_ATTEMPTS) -> T:
    """Repeat a *safe* database step (a compare-and-set or a read) on a transient error."""
    for attempt in range(1, attempts + 1):
        try:
            return step()
        except DBAPIError:
            if attempt == attempts:
                raise
            time.sleep(_RETRY_PAUSE_S * attempt)
    raise AssertionError("unreachable")


class Watchdog:
    """Heartbeat and deadline for one running job (decision 6a), in its own thread and sessions."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        job: ClaimedJob,
        *,
        interval_s: float = HEARTBEAT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sessions = sessions
        self._job = job
        self._interval_s = interval_s
        self._clock = clock
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"watchdog-{job.id}", daemon=True)
        self.expired_status: str | None = None

    def start(self) -> "Watchdog":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def _wait_s(self) -> float:
        until_deadline = self._job.deadline_monotonic - self._clock()
        if until_deadline > 0:
            return min(self._interval_s, until_deadline)
        return min(self._interval_s, 0.5)  # past our estimate: re-check soon by the database clock

    def _run(self) -> None:
        while not self._stop.wait(self._wait_s()):
            try:
                with self._sessions.begin() as session:
                    expired = session.execute(
                        statements.expire(self._job.id, self._job.token)
                    ).first()
                    if expired is not None:
                        self.expired_status = expired.status
                        logger.warning(
                            "job_deadline_exceeded", job_id=str(self._job.id), status=expired.status
                        )
                        return
                    if (
                        session.execute(statements.heartbeat(self._job.id, self._job.token)).first()
                        is not None
                    ):
                        continue
                    status = session.scalar(
                        select(AnalysisJob.status).where(AnalysisJob.id == self._job.id)
                    )
                    if status not in (JobStatus.RUNNING.value, JobStatus.CANCELLING.value):
                        return  # finished, reaped or deleted: nothing left to watch
            except DBAPIError as exc:
                # A missed heartbeat; four in a row and the reaper records worker_lost.
                logger.warning(
                    "job_heartbeat_failed", job_id=str(self._job.id), error_type=type(exc).__name__
                )


class JobRunner:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        storage: StorageBackend,
        models: ModelManager,
        *,
        deadline_s: int,
        max_image_bytes: int,
        max_image_pixels: int,
        device: Device = "cpu",
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        watchdog_enabled: bool = True,  # tests only: isolate the between-stage deadline check
    ) -> None:
        self._sessions = sessions
        self._storage = storage
        self._watchdog_enabled = watchdog_enabled
        self._models = models
        self._deadline_s = deadline_s
        self._max_image_bytes = max_image_bytes
        self._max_image_pixels = max_image_pixels
        self._device: Device = device
        self._heartbeat_interval_s = heartbeat_interval_s
        self._clock = clock

    # ── the job ───────────────────────────────────────────────

    def run(self, job_id: uuid.UUID) -> str:
        """Run one job; returns the outcome (for logs and tests). Never raises for a job's own
        failure: every failure is recorded on the job."""
        job = self._claim(job_id)
        if job is None:
            logger.info("job_not_claimed", job_id=str(job_id))
            return "not_claimed"
        logger.info("job_claimed", job_id=str(job.id), model_key=job.model_key)
        watchdog = Watchdog(
            self._sessions, job, interval_s=self._heartbeat_interval_s, clock=self._clock
        )
        if self._watchdog_enabled:
            watchdog.start()
        cpu_start = time.process_time()
        stage_times: dict[str, float] = {}
        try:
            self._checkpoint(job)
            if job.params.get("model_name") == job.model_key:
                try:
                    return self._workspace(job)
                except (_JobFailedError, _JobStoppedError):
                    raise
                except Exception as exc:
                    logger.error(
                        "pipeline_error", job_id=str(job.id), error_type=type(exc).__name__
                    )
                    return self._fail(
                        job, _JobFailedError(JobError.INFERENCE_FAILED, type(exc).__name__)
                    )
            with self._timed(stage_times, "decode_ms"):
                image = self._load_image(job)
            self._checkpoint(job)
            cold = (job.model_key, self._device) not in self._models.loaded_keys
            started = time.perf_counter()
            model = self._model(job)
            if cold:
                stage_times["load_ms"] = (time.perf_counter() - started) * 1000
            self._checkpoint(job)
            params = self._params(job)
            try:
                [output] = model.predict([image], params)
            except ModelError as exc:
                raise _JobFailedError(JobError.INFERENCE_FAILED, exc.reason) from None
            except Exception as exc:  # any detector failure fails this job, never the worker
                raise _JobFailedError(JobError.INFERENCE_FAILED, type(exc).__name__) from None
            self._checkpoint(job)
            return self._finish(job, output, stage_times, cpu_start)
        except _JobFailedError as failure:
            return self._fail(job, failure)
        except _JobStoppedError as stopped:
            logger.info("job_stopped", job_id=str(job.id), outcome=stopped.outcome)
            return stopped.outcome
        finally:
            watchdog.stop()

    # ── claim ─────────────────────────────────────────────────

    def _claim(self, job_id: uuid.UUID) -> ClaimedJob | None:
        token = uuid.uuid4()
        statement = statements.claim(
            job_id, deadline_s=self._deadline_s, device=self._device, claim_token=token
        )

        def attempt() -> tuple[bool, Any]:
            with self._sessions() as session:
                row = session.execute(statement).first()
                try:
                    session.commit()
                except DBAPIError:
                    return True, None  # outcome unknown
                return False, row

        ambiguous, row = _retry(attempt)
        if ambiguous:
            row = _retry(lambda: self._read_back_claim(job_id, token))
        if row is None:
            return None
        remaining = (row.deadline_at - row.database_now).total_seconds()
        return ClaimedJob(
            id=row.id,
            workspace_id=row.workspace_id,
            media_asset_id=row.media_asset_id,
            model_key=row.model_key,
            params=dict(row.params),
            token=token,
            deadline_monotonic=self._clock() + remaining,
        )

    def _read_back_claim(self, job_id: uuid.UUID, token: uuid.UUID) -> Any:
        """After an ambiguous claim commit: the job is ours only if it carries our token."""
        with self._sessions() as session:
            return session.execute(
                select(
                    AnalysisJob.id,
                    AnalysisJob.workspace_id,
                    AnalysisJob.media_asset_id,
                    AnalysisJob.model_key,
                    AnalysisJob.params,
                    AnalysisJob.deadline_at,
                    func.now().label("database_now"),
                ).where(
                    AnalysisJob.id == job_id,
                    AnalysisJob.claim_token == token,
                    AnalysisJob.status == JobStatus.RUNNING.value,
                )
            ).first()

    # ── stages ────────────────────────────────────────────────

    def _checkpoint(self, job: ClaimedJob) -> None:
        """Stop if the deadline passed, cancellation was requested, or the job is not ours."""
        if self._clock() >= job.deadline_monotonic:
            expired = self._write(statements.expire(job.id, job.token), returning_status=True)
            if expired is not None:
                logger.warning("job_deadline_exceeded", job_id=str(job.id), status=expired)
                raise _JobStoppedError(
                    "timeout" if expired == JobStatus.FAILED.value else "cancelled"
                )
        status = _retry(lambda: self._status(job))
        if status == JobStatus.CANCELLING.value:
            cancelled = self._write(
                statements.transition(
                    job.id, [JobStatus.CANCELLING], JobStatus.CANCELLED, claim_token=job.token
                )
            )
            raise _JobStoppedError("cancelled" if cancelled else "lost")
        if status != JobStatus.RUNNING.value:
            raise _JobStoppedError("lost")  # timed out, reaped or deleted meanwhile

    def _status(self, job: ClaimedJob) -> str | None:
        with self._sessions() as session:
            return session.scalar(
                select(AnalysisJob.status).where(
                    AnalysisJob.id == job.id, AnalysisJob.claim_token == job.token
                )
            )

    def _load_image(self, job: ClaimedJob) -> Image.Image:
        """The stored (cleaned) image, decoded again: the worker never trusts the stored file."""
        with self._sessions() as session:
            key = session.scalar(
                select(MediaAsset.storage_key).where(
                    MediaAsset.id == job.media_asset_id,
                    MediaAsset.workspace_id == job.workspace_id,
                )
            )
        if key is None:
            raise _JobFailedError(JobError.MEDIA_UNAVAILABLE, "media_missing")
        try:
            with self._storage.open(StorageKey(key)) as handle:
                data = handle.read(self._max_image_bytes + 1)
        except (StorageError, InvalidStorageKeyError) as exc:
            raise _JobFailedError(JobError.MEDIA_UNAVAILABLE, type(exc).__name__) from None
        image_format = detect_format(data)
        if image_format is None or len(data) > self._max_image_bytes:
            raise _JobFailedError(JobError.DECODE_FAILED, "not_an_accepted_image")
        try:
            with Image.open(io.BytesIO(data), formats=[image_format.pillow_format]) as raw:
                if raw.width * raw.height > self._max_image_pixels:
                    raise _JobFailedError(JobError.DECODE_FAILED, "too_many_pixels")
                raw.load()
                upright = ImageOps.exif_transpose(raw)
                return (upright or raw).convert("RGB")
        except _JobFailedError:
            raise
        except Exception as exc:  # untrusted input: any decoder failure
            raise _JobFailedError(JobError.DECODE_FAILED, type(exc).__name__) from None

    def _workspace(self, job: ClaimedJob) -> str:
        from sqlalchemy import update

        from visioniq.ml.analysis import benchmark, infer
        from visioniq.modules.analysis.pipelines import video

        cpu_start = time.process_time()
        start = self._clock()

        def progress(value: int) -> None:
            self._checkpoint(job)
            with self._sessions.begin() as session:
                session.execute(
                    update(AnalysisJob)
                    .where(
                        AnalysisJob.id == job.id,
                        AnalysisJob.claim_token == job.token,
                        AnalysisJob.status == "running",
                    )
                    .values(progress=value)
                )

        opts = job.params
        key = job.model_key
        task = opts["task"]
        output = io.BytesIO()
        mime = None
        if task == "anomaly_fit":
            from dataclasses import replace

            from visioniq.modules.analysis.jobs import calibration

            scores = []
            fit_frames = []
            for index, mid in enumerate(opts["media_ids"]):
                progress(index * 100 // len(opts["media_ids"]))
                reference = self._load_image(replace(job, media_asset_id=uuid.UUID(mid)))
                score, _, metrics = infer(reference, key, 0.5)
                scores.append(float(score["score"]))
                fit_frames.append(metrics)
            from statistics import fmean, pstdev

            result = dict(
                calibration(scores),
                fit_samples=fit_frames,
                scores=scores,
                statistics={
                    "min": min(scores),
                    "mean": fmean(scores),
                    "max": max(scores),
                    "stddev": pstdev(scores),
                },
                calibration={
                    "score_quantile": 0.995,
                    "reference_quantile": 0.95,
                    "step": 0.01,
                    "method": key,
                },
            )
        elif task in ("video", "tracking"):
            with self._sessions() as session:
                asset = session.scalar(
                    select(MediaAsset).where(
                        MediaAsset.id == job.media_asset_id,
                        MediaAsset.workspace_id == job.workspace_id,
                    )
                )
                if not asset or not asset.duration:
                    raise _JobFailedError(JobError.MEDIA_UNAVAILABLE, "missing")
                duration = asset.duration
                storage_key = StorageKey(asset.storage_key)
            with self._storage.open(storage_key) as source:
                result = video(source, output, job, duration, progress)
            mime = "image/gif"
        else:
            image = self._load_image(job)
            self._checkpoint(job)
            if task in ("benchmark", "comparison"):
                keys = [key] + ([opts["compare"]] if opts.get("compare") else [])
                result = benchmark(image, keys, opts, opts["threshold"], progress)
            else:
                result, render, times = infer(image, key, opts["threshold"], opts["top_k"])
                result.update(times)
                if task != "classification":
                    mime = "image/png"
                    render.save(output, "PNG")
        self._checkpoint(job)
        timing = {"total_ms": (self._clock() - start) * 1000}
        boxes = result.get("detections", [])
        from collections import Counter

        summary: dict[str, object] = {
            "task": task,
            "detections": len(boxes),
            "classes": dict(Counter(d["label"] for d in boxes)),
        }
        if task == "anomaly_fit":
            summary.update(
                threshold=result["threshold"],
                p95=result["p95"],
                statistics=result["statistics"],
                calibration=result["calibration"],
            )
        with self._sessions.begin() as session:
            stmt = (
                statements.succeed(job.id, claim_token=job.token, timings=timing, summary=summary)
                .where(AnalysisJob.deadline_at > func.clock_timestamp())
                .values(
                    progress=100,
                    result=result,
                    artifact=output.getvalue() or None,
                    artifact_type=mime,
                )
            )
            won = session.scalar(stmt)
            if won:
                from visioniq.modules.analysis.models import PerformanceMeasurement
                from visioniq.modules.performance.observe import observation

                samples = (
                    result.get("fit_samples")
                    or result.get("frames")
                    or [v for run in result.get("runs", []) for v in run["samples"]]
                    or [result]
                )
                session.add(
                    observation(
                        job.id, job.workspace_id, task, key, samples, timing["total_ms"], cpu_start
                    )
                )
                for run in result.get("runs", []):
                    for step, values in enumerate(run["samples"]):
                        session.add(
                            PerformanceMeasurement(
                                job_id=job.id,
                                model_key=run["model"],
                                iteration=step,
                                samples=values,
                            )
                        )
                for index, d in enumerate(boxes):
                    x1, y1, x2, y2 = d["box"]
                    session.add(
                        Detection(
                            job_id=job.id,
                            ordinal=index,
                            class_id=d["label_id"],
                            class_name=d["label"],
                            confidence=d["score"],
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                        )
                    )
        if not won:
            self._checkpoint(job)
            return self._after_lost_write(job)
        return "succeeded"

    def _model(self, job: ClaimedJob) -> Any:
        try:
            return self._models.get(job.model_key, self._device)
        except ModelError as exc:
            raise _JobFailedError(JobError.MODEL_UNAVAILABLE, exc.reason) from None
        except Exception as exc:
            raise _JobFailedError(JobError.MODEL_UNAVAILABLE, type(exc).__name__) from None

    @staticmethod
    def _params(job: ClaimedJob) -> InferenceParams:
        try:
            return InferenceParams(confidence=float(job.params["confidence"]))
        except (KeyError, TypeError, ValueError):
            raise _JobFailedError(JobError.INFERENCE_FAILED, "invalid_params") from None

    @staticmethod
    @contextmanager
    def _timed(times: dict[str, float], name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            times[name] = (time.perf_counter() - started) * 1000

    # ── outcome writes ────────────────────────────────────────

    def _write(self, statement: Any, *, returning_status: bool = False) -> Any:
        """One compare-and-set in its own transaction, retried on a transient error. Safe: a
        compare-and-set that already applied matches nothing the second time."""

        def attempt() -> Any:
            with self._sessions.begin() as session:
                row = session.execute(statement).first()
            if row is None:
                return None
            return row.status if returning_status else row.id

        return _retry(attempt)

    def _fail(self, job: ClaimedJob, failure: _JobFailedError) -> str:
        failed = self._write(
            statements.transition(
                job.id,
                [JobStatus.RUNNING],
                JobStatus.FAILED,
                error=failure.error,
                claim_token=job.token,
            )
        )
        if failed is not None:
            logger.info(
                "job_failed", job_id=str(job.id), error=failure.error.value, reason=failure.reason
            )
            return f"failed:{failure.error.value}"
        return self._after_lost_write(job)

    def _after_lost_write(self, job: ClaimedJob) -> str:
        """A final write matched nothing: honour a cancellation, otherwise the job ended
        elsewhere (timed out, reaped or deleted) and this worker's results are discarded."""
        cancelled = self._write(
            statements.transition(
                job.id, [JobStatus.CANCELLING], JobStatus.CANCELLED, claim_token=job.token
            )
        )
        if cancelled is not None:
            logger.info("job_cancelled", job_id=str(job.id))
            return "cancelled"
        logger.info("job_results_discarded", job_id=str(job.id))
        return "discarded"

    def _finish(
        self,
        job: ClaimedJob,
        output: DetectionOutput,
        stage_times: dict[str, float],
        cpu_start: float,
    ) -> str:
        timings = {
            "decode_ms": stage_times.get("decode_ms", 0.0),
            "preprocess_ms": output.timings.preprocess_ms,
            "inference_ms": output.timings.inference_ms,
            "postprocess_ms": output.timings.postprocess_ms,
        }
        timings["total_ms"] = sum(timings.values())
        counts = Counter(d.label for d in output.detections)
        summary: dict[str, object] = {
            "detections": len(output.detections),
            "classes": dict(sorted(counts.items())),
            "image": {"width": output.width, "height": output.height},
        }
        rows = [
            {
                "job_id": job.id,
                "ordinal": ordinal,
                "class_id": d.class_id,
                "class_name": d.label,
                "confidence": d.score,
                "x1": d.x1,
                "y1": d.y1,
                "x2": d.x2,
                "y2": d.y2,
            }
            for ordinal, d in enumerate(output.detections)
        ]
        statement = statements.succeed(
            job.id, claim_token=job.token, timings=timings, summary=summary
        )
        for attempt in (1, 2):
            with self._sessions() as session:
                try:
                    if session.execute(statement).first() is None:
                        session.rollback()
                        return self._after_lost_write(job)
                    if rows:
                        session.execute(insert(Detection), rows)
                    from visioniq.modules.performance.observe import observation

                    session.add(
                        observation(
                            job.id,
                            job.workspace_id,
                            "detection",
                            job.model_key,
                            [dict(timings, **stage_times)],
                            timings["total_ms"],
                            cpu_start,
                        )
                    )
                except DBAPIError as exc:
                    session.rollback()  # nothing was committed: the same transaction is safe again
                    if attempt == 2:
                        logger.error(
                            "job_finish_failed", job_id=str(job.id), error_type=type(exc).__name__
                        )
                        return "finish_failed"
                    continue
                try:
                    session.commit()
                except DBAPIError:
                    outcome = self._after_ambiguous_commit(job)
                    if outcome == "retry" and attempt == 1:
                        continue
                    return "finish_failed" if outcome == "retry" else outcome
            logger.info(
                "job_succeeded",
                job_id=str(job.id),
                detections=len(rows),
                total_ms=round(timings["total_ms"], 1),
            )
            return "succeeded"
        return "finish_failed"

    def _after_ambiguous_commit(self, job: ClaimedJob) -> str:
        """The final commit's outcome is unknown: read the job back instead of retrying blindly."""
        logger.warning("job_commit_outcome_unknown", job_id=str(job.id))
        try:
            status = _retry(lambda: self._status(job))
        except DBAPIError:
            return "finish_failed"  # left running: the watchdog or the reaper records it
        if status == JobStatus.SUCCEEDED.value:
            return "succeeded"
        if status == JobStatus.RUNNING.value:
            return "retry"  # not committed; the same compare-and-set transaction is safe again
        return self._after_lost_write(job) if status == JobStatus.CANCELLING.value else "discarded"
