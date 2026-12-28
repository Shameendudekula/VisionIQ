"""The live-detection worker (ADR-0015): ``python -m visioniq.worker.channel``.

One process, one inference at a time. It takes requests from its own Redis queue
(:func:`~visioniq.modules.live.protocol.queue_key`) in arrival order, decodes the frame, runs the
detector (and, when the camera session asked for it, ByteTrack), and replies on the session's
reply list. A request whose deadline has passed is skipped: the API has stopped waiting for it,
so the worker never builds a backlog of stale frames.

- **Sessions** (model, threshold, tracker) live in this process's memory. ``open`` loads the model
  (so the first frame is not slow) and creates the tracker; ``close`` forgets the session, and so
  does two minutes without a request (the API may have died). The API picks a worker per camera
  session, so a session's frames always reach the worker that holds its tracker.
- **Frames** must be JPEG, PNG or WebP within the live byte and pixel limits; anything else is
  answered ``frame_invalid`` or ``frame_too_large`` and never reaches the model.
- **Models:** the detection models of the job registry (plus the development fake when its
  setting enables it), loaded lazily by a :class:`~visioniq.ml.manager.ModelManager`.
- **Camera modes:** a session opened with a ``mode`` (``detect``, ``match``, ``trained``) runs
  exactly what the per-frame HTTP endpoint's frame task runs (:class:`CameraModes`: the
  corroborated Faster R-CNN, the ResNet-50 item descriptor, the generated-item classifier), on a
  frame prepared exactly as that endpoint prepares it, so both transports give the same results.
- **Status:** a report with role ``live`` (weights, loads, open sessions) every
  ``VISIONIQ_WORKER_STATUS_INTERVAL_S``; the API refuses a model no live worker reports available.
- **Health:** a heartbeat file (``VISIONIQ_LIVE_HEARTBEAT_FILE``) records every loop pass;
  ``--check`` reads it (exit 0 healthy, 1 unhealthy).

It never touches PostgreSQL or the media storage: the API records the measurements. SIGTERM or
SIGINT stops it after the current request.
"""

import argparse
import functools
import io
import json
import resource
import signal
import struct
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import FrameType
from typing import Any, Final, cast

from PIL import Image, ImageOps
from redis import Redis
from redis.exceptions import RedisError

from visioniq.core.config import ConfigurationError, Settings, get_worker_settings
from visioniq.core.logging import configure_logging, get_logger
from visioniq.ml.base import DetectionModel
from visioniq.ml.devices import Device, resolve_device
from visioniq.ml.errors import ModelError, UnknownModelError
from visioniq.ml.manager import ModelManager
from visioniq.ml.types import Detection, InferenceParams, ModelSpec, Task
from visioniq.modules.live import protocol
from visioniq.modules.live.detector import create_model, live_models
from visioniq.modules.model_catalog.status import worker_id
from visioniq.modules.notifications.health import (
    HeartbeatWriter,
    NotifierState,
    read_heartbeat,
)
from visioniq.worker.model_status import StatusReporter
from visioniq.worker.wake import touch_activity

logger = get_logger(__name__)

POLL_TIMEOUT_S: Final = 1
PAYLOAD: Final = "_payload"  # a reply's binary payload, removed before the header is encoded
STALE_HEARTBEAT_S: Final = 30.0
_LOW_SCORE: Final = 0.1  # ByteTrack's second association (same as video analysis)


class FrameError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def decode_frame(data: bytes, *, max_bytes: int, max_pixels: int) -> Image.Image:
    """An upright RGB image, or :class:`FrameError`. The pixel count is checked from the header,
    before any pixel is decoded."""
    if len(data) > max_bytes:
        raise FrameError(protocol.FRAME_TOO_LARGE)
    if not protocol.looks_like_image(data):
        raise FrameError(protocol.FRAME_INVALID)
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.format not in ("JPEG", "PNG", "WEBP"):
                raise FrameError(protocol.FRAME_INVALID)
            width, height = opened.size
            if width < 1 or height < 1:
                raise FrameError(protocol.FRAME_INVALID)
            if width * height > max_pixels:
                raise FrameError(protocol.FRAME_TOO_LARGE)
            opened.load()
            return ImageOps.exif_transpose(opened).convert("RGB")
    except FrameError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise FrameError(protocol.FRAME_INVALID) from None


def mode_frame(data: bytes, *, max_bytes: int) -> Image.Image:
    """The frame a camera mode runs on: the HTTP endpoint's checks (JPEG only, at most 640 x 480
    pixels and 1280 on a side) and its re-encoding (JPEG quality 88, metadata dropped), so the
    model sees the same pixels whichever transport carried the frame."""
    if len(data) > max_bytes:
        raise FrameError(protocol.FRAME_TOO_LARGE)
    if not data.startswith(b"\xff\xd8\xff"):
        raise FrameError(protocol.FRAME_INVALID)
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as opened:
            if (
                opened.width * opened.height > protocol.MODE_FRAME_PIXELS
                or max(opened.size) > protocol.MODE_FRAME_SIDE
            ):
                raise FrameError(protocol.FRAME_TOO_LARGE)
            pixels = opened.convert("RGB")
            pixels.info.clear()
        buffer = io.BytesIO()
        pixels.save(buffer, "JPEG", quality=protocol.MODE_JPEG_QUALITY)
        buffer.seek(0)
        return Image.open(buffer, formats=["JPEG"]).convert("RGB")
    except FrameError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise FrameError(protocol.FRAME_INVALID) from None


@dataclass(frozen=True, slots=True)
class CameraModes:
    """The functions behind the camera modes (the HTTP frame task's, by default); tests inject
    stand-ins. ``detect`` and ``trained`` take a threshold; ``preload`` loads a mode's models and
    ``ready`` says whether its checkpoint (and, for ``trained``, its training data) is present."""

    detect: Callable[[Image.Image, float], tuple[dict[str, Any], dict[str, float]]]
    match: Callable[[Image.Image], dict[str, Any]]
    trained: Callable[[Image.Image, float], dict[str, Any]]
    ready: Callable[[str], str | None]
    preload: Callable[[str], None]


def catalogue_modes() -> CameraModes:
    """The real camera modes (ML environment only; imported on first use)."""

    def detect(image: Image.Image, threshold: float) -> tuple[dict[str, Any], dict[str, float]]:
        from visioniq.ml.live_checks import detect_frame

        return detect_frame(image, threshold)

    def match(image: Image.Image) -> dict[str, Any]:
        from visioniq.ml.item_features import describe_crop

        return describe_crop(image)

    def trained(image: Image.Image, threshold: float) -> dict[str, Any]:
        from visioniq.ml.generated_items import detect_trained

        return detect_trained(image, threshold)

    def ready(mode: str) -> str | None:
        from visioniq.ml.catalogue import CLS, DET, available
        from visioniq.ml.generated_items import installed

        if not available(CLS if mode == "match" else DET):
            return protocol.CHECKPOINT_UNAVAILABLE
        if mode == "trained" and not installed():
            return protocol.TRAINED_UNAVAILABLE
        return None

    def preload(mode: str) -> None:
        from visioniq.ml.analysis import load
        from visioniq.ml.catalogue import CLS, DET

        if mode == "match":
            load(CLS)
            return
        load(DET, live=True)
        if mode == "detect":
            load(CLS)  # the corroboration of easily confused labels
        else:
            from visioniq.ml.generated_items import live_fit

            live_fit()

    return CameraModes(detect, match, trained, ready, preload)


@dataclass(slots=True)
class LiveSession:
    model_key: str
    confidence: float
    tracker: Any  # visioniq.ml.motion.ByteTracker when tracking, else None
    last_used: float
    mode: str | None = None  # a camera mode (protocol.MODES), or None for the registry detector


def _tracker(confidence: float, fps: float) -> Any:
    from visioniq.ml.motion import ByteTracker  # NumPy and SciPy: ML environment only

    return ByteTracker(
        frame_rate=fps,
        high_threshold=min(max(confidence, _LOW_SCORE), 0.95),
        low_threshold=_LOW_SCORE,
    )


class LiveEngine:
    """The request handling, without Redis (tests drive it directly)."""

    def __init__(
        self,
        models: ModelManager,
        device: Device,
        *,
        max_frame_bytes: int,
        max_frame_pixels: int,
        clock: Callable[[], float] = time.monotonic,
        modes: CameraModes | None = None,
    ) -> None:
        self._modes = modes if modes is not None else catalogue_modes()
        self._models = models
        self._device = device
        self._max_bytes = max_frame_bytes
        self._max_pixels = max_frame_pixels
        self._clock = clock
        self._sessions: dict[str, LiveSession] = {}
        self._lock = threading.Lock()

    @property
    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def handle(self, header: dict[str, Any], payload: bytes) -> dict[str, Any] | None:
        op = header.get("op")
        if op == protocol.OPEN:
            return self.open(header)
        if op == protocol.FRAME:
            return self.frame(header, payload)
        if op == protocol.CLOSE:
            self.close(str(header.get("session", "")))
            return None
        return None

    def _detector(self, key: str) -> tuple[DetectionModel, float | None]:
        """The loaded detector and, if this call loaded it, the load time."""
        spec: ModelSpec | None = self._models.specs.get(key)
        if spec is None:
            raise FrameError(protocol.MODEL_UNAVAILABLE)
        if spec.task is not Task.DETECTION:
            raise FrameError(protocol.MODEL_TASK_MISMATCH)
        before = time.perf_counter()
        was_loaded = (key, self._device) in self._models.loaded_keys
        try:
            model = self._models.get(key, self._device)
        except UnknownModelError:
            raise FrameError(protocol.MODEL_UNAVAILABLE) from None
        except ModelError as exc:
            logger.warning("live_model_load_failed", model=key, reason=exc.reason)
            raise FrameError(protocol.LOAD_FAILED) from None
        except Exception as exc:
            logger.warning("live_model_load_failed", model=key, error_type=type(exc).__name__)
            raise FrameError(protocol.LOAD_FAILED) from None
        if not isinstance(model, DetectionModel):
            raise FrameError(protocol.MODEL_TASK_MISMATCH)
        load_ms = None if was_loaded else (time.perf_counter() - before) * 1000
        return model, load_ms

    def open(self, header: dict[str, Any]) -> dict[str, Any]:
        if header.get("mode") is not None:
            return self._open_mode(header)
        session_id = str(header.get("session", ""))
        key = str(header.get("model", ""))
        confidence = _clamp(header.get("confidence"), 0.05, 0.95, 0.5)
        fps = _clamp(header.get("fps"), 1.0, 30.0, 10.0)
        try:
            model, load_ms = self._detector(key)
            tracker = _tracker(confidence, fps) if header.get("track") else None
        except FrameError as exc:
            return {"op": protocol.ERROR, "code": exc.code}
        except ImportError:
            return {"op": protocol.ERROR, "code": "tracking_unavailable"}
        with self._lock:
            self._sessions[session_id] = LiveSession(key, confidence, tracker, self._clock())
        return {
            "op": protocol.OPENED,
            "device": self._device,
            "load_ms": load_ms,
            "classes": len(model.spec.class_names),
            "tracking": tracker is not None,
        }

    def _open_mode(self, header: dict[str, Any]) -> dict[str, Any]:
        mode = header.get("mode")
        if mode not in protocol.MODES or header.get("track"):
            return {"op": protocol.ERROR, "code": protocol.MODEL_TASK_MISMATCH}
        problem = self._modes.ready(mode)
        if problem is not None:
            return {"op": protocol.ERROR, "code": problem}
        before = time.perf_counter()
        try:
            self._modes.preload(mode)
        except Exception as exc:
            logger.warning("live_model_load_failed", mode=mode, error_type=type(exc).__name__)
            return {"op": protocol.ERROR, "code": protocol.LOAD_FAILED}
        load_ms = (time.perf_counter() - before) * 1000
        confidence = _clamp(header.get("confidence"), 0.0, 1.0, 0.5)
        with self._lock:
            self._sessions[str(header.get("session", ""))] = LiveSession(
                str(header.get("model", "")), confidence, None, self._clock(), mode
            )
        return {
            "op": protocol.OPENED,
            "device": self._device,
            "load_ms": load_ms,
            "classes": None,
            "tracking": False,
            "mode": mode,
        }

    def _frame_mode(self, session: LiveSession, seq: Any, payload: bytes) -> dict[str, Any]:
        """One frame of a camera mode: what the HTTP frame task does, timed the same way."""
        cpu_started = time.process_time()
        started = time.perf_counter()
        try:
            image = mode_frame(payload, max_bytes=self._max_bytes)
        except FrameError as exc:
            return {"op": protocol.ERROR, "seq": seq, "code": exc.code}
        decode_ms = (time.perf_counter() - started) * 1000
        try:
            if session.mode == "match":
                result = self._modes.match(image)
            elif session.mode == "trained":
                result = self._modes.trained(image, session.confidence)
            else:
                result, times = self._modes.detect(image, session.confidence)
                result = {**result, **times}
        except Exception as exc:
            logger.warning("live_inference_failed", error_type=type(exc).__name__)
            return {"op": protocol.ERROR, "seq": seq, "code": protocol.INFERENCE_FAILED}
        body: dict[str, Any] = {
            "detections": [
                {**row, "track_id": None}
                for row in result.get("detections") or []
                if isinstance(row, dict)
            ]
        }
        for key in ("embedding", "prediction", "unconfirmed"):
            if key in result:
                body[key] = result[key]
        try:
            encoded = protocol.encode_body(body)
        except (TypeError, ValueError, struct.error):
            logger.warning("live_result_unencodable", mode=session.mode)
            return {"op": protocol.ERROR, "seq": seq, "code": protocol.INFERENCE_FAILED}
        return {
            "op": protocol.RESULT,
            "seq": seq,
            "width": image.width,
            "height": image.height,
            "detections": None,  # in the payload
            "decode_ms": decode_ms,
            "preprocess_ms": _milliseconds(result.get("pre_ms")),
            "inference_ms": _milliseconds(result.get("inference_ms")),
            "postprocess_ms": _milliseconds(result.get("post_ms")),
            "worker_ms": (time.perf_counter() - started) * 1000,
            "cpu_ms": (time.process_time() - cpu_started) * 1000,
            "load_ms": None,
            "device": self._device,
            "rss_mb": _rss_mb(),
            "accelerator_mb": None,
            "body_bytes": len(encoded),
            PAYLOAD: encoded,
        }

    def close(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def expire_idle(self) -> int:
        cutoff = self._clock() - protocol.IDLE_SESSION_S
        with self._lock:
            stale = [k for k, s in self._sessions.items() if s.last_used < cutoff]
            for key in stale:
                del self._sessions[key]
        return len(stale)

    def frame(self, header: dict[str, Any], payload: bytes) -> dict[str, Any]:
        seq = header.get("seq")
        with self._lock:
            session = self._sessions.get(str(header.get("session", "")))
        if session is None:
            return {"op": protocol.ERROR, "seq": seq, "code": protocol.SESSION_UNKNOWN}
        session.last_used = self._clock()
        if session.mode is not None:
            if "confidence" in header:
                session.confidence = _clamp(header["confidence"], 0.0, 1.0, session.confidence)
            return self._frame_mode(session, seq, payload)
        if "confidence" in header:
            session.confidence = _clamp(header["confidence"], 0.05, 0.95, session.confidence)
            if session.tracker is not None:
                session.tracker.high_threshold = min(max(session.confidence, _LOW_SCORE), 0.95)
        cpu_started = time.process_time()
        started = time.perf_counter()
        try:
            image = decode_frame(payload, max_bytes=self._max_bytes, max_pixels=self._max_pixels)
            decode_ms = (time.perf_counter() - started) * 1000
            model, load_ms = self._detector(session.model_key)
            detect_at = (
                min(session.confidence, _LOW_SCORE)
                if session.tracker is not None
                else session.confidence
            )
            try:
                (output,) = model.predict([image], InferenceParams(confidence=detect_at))
            except Exception as exc:
                logger.warning("live_inference_failed", error_type=type(exc).__name__)
                raise FrameError(protocol.INFERENCE_FAILED) from None
        except FrameError as exc:
            return {"op": protocol.ERROR, "seq": seq, "code": exc.code}
        track_started = time.perf_counter()
        detections = _entries(session, output.detections)
        track_ms = (time.perf_counter() - track_started) * 1000
        timings = output.timings
        return {
            "op": protocol.RESULT,
            "seq": seq,
            "width": output.width,
            "height": output.height,
            "detections": detections,
            "decode_ms": decode_ms,
            "preprocess_ms": timings.preprocess_ms,
            "inference_ms": timings.inference_ms,
            # Tracking is part of turning the model's output into results.
            "postprocess_ms": timings.postprocess_ms + track_ms,
            "worker_ms": (time.perf_counter() - started) * 1000,
            "cpu_ms": (time.process_time() - cpu_started) * 1000,
            "load_ms": load_ms,
            "device": self._device,
            "rss_mb": _rss_mb(),
            "accelerator_mb": None,
        }


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1048576 if sys.platform == "darwin" else 1024
    )


def _milliseconds(value: Any) -> float:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0.0


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    return min(max(float(value), low), high)


def _entries(session: LiveSession, detections: Sequence[Detection]) -> list[dict[str, Any]]:
    if session.tracker is not None:
        return [
            {
                "class_id": t.class_id,
                "label": t.label,
                "score": round(t.score, 4),
                "box": [round(t.x1, 1), round(t.y1, 1), round(t.x2, 1), round(t.y2, 1)],
                "track_id": t.track_id,
            }
            for t in session.tracker.update(detections)
            if t.x2 > t.x1 and t.y2 > t.y1
        ]
    return [
        {
            "class_id": d.class_id,
            "label": d.label,
            "score": round(d.score, 4),
            "box": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)],
            "track_id": None,
        }
        for d in detections
        if d.score >= session.confidence
    ]


class LiveWorker:
    """The Redis loop around a :class:`LiveEngine`."""

    def __init__(
        self,
        redis: Redis,
        engine: LiveEngine,
        *,
        worker: str,
        heartbeat: HeartbeatWriter | None = None,
        wall_clock: Callable[[], float] = time.time,
        poll_s: float = POLL_TIMEOUT_S,
        on_request: Callable[[], None] = lambda: None,
    ) -> None:
        self._poll_s = poll_s
        self._on_request = on_request
        self._redis = redis
        self._engine = engine
        self._queue = protocol.queue_key(worker)
        self._heartbeat = heartbeat
        self._wall_clock = wall_clock
        self.handled = 0
        self.skipped = 0

    def run(self, stop: threading.Event) -> None:
        last_beat = 0.0
        while not stop.is_set():
            try:
                self.poll_once(self._poll_s)
            except RedisError as exc:
                logger.warning("live_redis_error", error_type=type(exc).__name__)
                if self._heartbeat is not None:
                    self._heartbeat.failure(type(exc).__name__)
                stop.wait(1.0)
                continue
            self._engine.expire_idle()
            if self._heartbeat is not None and time.monotonic() - last_beat >= 5:
                self._heartbeat.success()
                last_beat = time.monotonic()

    def poll_once(self, timeout: float = POLL_TIMEOUT_S) -> bool:
        """Handle at most one request; ``False`` when none arrived within ``timeout``."""
        item = cast(list[Any] | None, self._redis.brpop([self._queue], timeout=timeout))
        if item is None:
            return False
        _, raw = item
        try:
            header, payload = protocol.decode(raw if isinstance(raw, bytes) else raw.encode())
        except protocol.ProtocolError:
            logger.warning("live_message_invalid")  # never logs the content
            return True
        session = str(header.get("session", ""))
        deadline = header.get("deadline")
        if isinstance(deadline, int | float) and self._wall_clock() > deadline:
            self.skipped += 1
            if header.get("op") == protocol.CLOSE:
                self._engine.close(session)
            return True
        reply = self._engine.handle(header, payload)
        self.handled += 1
        self._on_request()
        if reply is not None and session:
            payload = reply.pop(PAYLOAD, b"")
            try:
                message = protocol.encode(reply, payload)
            except (protocol.ProtocolError, TypeError, ValueError):
                # Never let one unencodable reply stop the worker: the session gets an error.
                logger.warning("live_reply_unencodable", op=reply.get("op"))
                message = protocol.encode(
                    {"op": protocol.ERROR, "seq": reply.get("seq"), "code": "inference_failed"}
                )
            key = protocol.reply_key(session)
            pipe = self._redis.pipeline(transaction=False)
            pipe.lpush(key, message)
            pipe.pexpire(key, protocol.REPLY_TTL_MS)
            pipe.execute()
        return True


def check(settings: Settings, *, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> int:
    """Health check (separate process). Prints one JSON line; exit 0 healthy, 1 unhealthy."""
    heartbeat, problem = read_heartbeat(settings.live_heartbeat_file)
    if heartbeat is None:
        problems = [f"heartbeat {problem}"]
    elif heartbeat.state is not NotifierState.RUNNING:
        problems = [f"state {heartbeat.state.value}"]
    elif now() - heartbeat.beat_at > timedelta(seconds=STALE_HEARTBEAT_S):
        problems = ["heartbeat stale"]
    else:
        problems = []
    status = "unhealthy" if problems else "healthy"
    sys.stdout.write(json.dumps({"status": status, "problems": problems}) + "\n")
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m visioniq.worker.channel", description=__doc__)
    parser.add_argument("--check", action="store_true", help="health check (exit 0 healthy)")
    args = parser.parse_args(argv)
    try:
        settings = get_worker_settings()
    except ConfigurationError as exc:
        raise SystemExit(f"{parser.prog}: {exc}") from None
    configure_logging(settings)
    if args.check:
        return check(settings)

    specs = live_models(settings)
    device = resolve_device("cpu", model_key="live")
    models = ModelManager(
        specs,
        functools.partial(_build, models_dir=settings.model_cache),
        max_loaded=1,
    )
    engine = LiveEngine(
        models,
        device,
        max_frame_bytes=settings.live_max_frame_bytes,
        max_frame_pixels=settings.live_max_frame_pixels,
    )
    redis = Redis.from_url(str(settings.redis_url), socket_timeout=5, socket_connect_timeout=2)
    identity = worker_id("live")
    reporter = StatusReporter(
        redis,
        worker=identity,
        role="live",
        device=device,
        manager=models,
        specs=specs,
        models_dir=settings.model_cache,
        interval_s=settings.worker_report_interval_s,
        sessions=lambda: engine.session_count,
        snapshot=settings.ml_on_demand,
    )
    heartbeat = HeartbeatWriter(settings.live_heartbeat_file)
    heartbeat.start()
    worker = LiveWorker(
        redis,
        engine,
        worker=identity,
        heartbeat=heartbeat,
        poll_s=settings.channel_poll_s,
        on_request=lambda: touch_activity(settings.ml_activity_file),
    )
    stop = threading.Event()

    def request_stop(signum: int, _frame: FrameType | None) -> None:
        logger.info("live_worker_stopping", signal=signal.Signals(signum).name)
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    reporter.start()
    logger.info("live_worker_started", device=device, models=len(specs))
    try:
        worker.run(stop)
    except BaseException as exc:
        heartbeat.failed(type(exc).__name__)
        logger.exception("live_worker_crashed", error_type=type(exc).__name__)
        raise
    finally:
        reporter.stop()
        models.unload_all()
        redis.close()
    heartbeat.stopped()
    logger.info("live_worker_stopped", handled=worker.handled, skipped=worker.skipped)
    return 0


def _build(spec: ModelSpec, *, models_dir: Any) -> Any:
    return create_model(spec, models_dir)


if __name__ == "__main__":
    sys.exit(main())
