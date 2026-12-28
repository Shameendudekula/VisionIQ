"""One camera session on the API side (ADR-0015; docs/api-reference.md#live-detection).

**Admission.** The WebSocket handshake must carry exactly one allowed ``Origin`` (cross-site
WebSocket hijacking); the session cookie must name a valid session; the first message (``start``)
must carry the CSRF token of that session. The model must be a detection model that a live
worker reports available, and the user may hold at most ``VISIONIQ_LIVE_MAX_SESSIONS_PER_USER``
sessions at once (a Redis slot that expires on its own).

**Backpressure.** Exactly one frame per session is with the worker at a time, and at most
:data:`MAX_DISPATCH_FPS` are sent per second. Frames that arrive meanwhile replace the waiting one
(only the newest is kept, counted as ``dropped``), so memory per session is bounded by one frame
and the stream never falls behind the camera.

**Lifetime.** The session ends when the client sends ``stop`` or disconnects, after
``VISIONIQ_LIVE_MAX_SESSION_S``, after :data:`IDLE_LIMIT_S` without a frame, when the sign-in
session is revoked (checked every :data:`REAUTH_INTERVAL_S`), or when the worker stops answering
(``VISIONIQ_LIVE_FRAME_TIMEOUT_S`` per frame).

**Camera modes.** A ``start`` with a ``mode`` (``detect``, ``match`` or ``trained``; no tracking)
runs what ``POST /api/v1/live`` runs, on Faster R-CNN (ResNet-50 for ``match``), with the same
admission checks and messages: a deployment can then carry every live-camera mode over this one
socket instead of one HTTP request (and about two dozen Redis commands) per frame.

**Measurements.** Every :data:`CHUNK_FRAMES` processed frames, and at the end, one
``performance_measurements`` row (``source`` ``live``) with the worker's own per-frame times.
"""

import asyncio
import collections
import contextlib
import json
import math
import statistics
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Annotated, Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from redis.exceptions import RedisError
from sqlalchemy import insert
from sqlalchemy.exc import DBAPIError
from starlette.datastructures import Headers
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from visioniq.core.config import Settings
from visioniq.core.limits import (
    LIVE_ALL_SESSIONS_KEY,
    LIVE_ALLOWANCE_USED,
    LIVE_USER_ALLOWANCE_USED,
    PAUSED_MESSAGE,
    RUNTIME_ALLOWANCE_MESSAGE,
    charge_live,
    runtime_allowance_used,
)
from visioniq.core.logging import get_logger
from visioniq.core.resources import AppResources
from visioniq.core.security.cookies import request_cookies
from visioniq.core.security.csrf import verify_csrf_token
from visioniq.core.security.session_tokens import session_token_hash_from_cookie
from visioniq.ml.catalogue import CLS, DET, TASKS, available
from visioniq.ml.generated_items import installed
from visioniq.ml.types import ModelSpec, Task
from visioniq.modules.identity.service import IdentityService
from visioniq.modules.live import protocol
from visioniq.modules.live.detector import live_models
from visioniq.modules.live.resources import OPEN_TIMEOUT_S, LiveResources
from visioniq.modules.model_catalog.status import WorkerReport, read_reports, report_options
from visioniq.modules.performance.models import PerformanceMeasurement
from visioniq.worker.wake import request_wake_async

# On-demand runtime start (VISIONIQ_ML_ON_DEMAND): how long a new camera session waits for a live
# worker, how often it looks, and how often it re-sends the wake request and a `loading` notice.
RUNTIME_START_WAIT_S = 240.0
RUNTIME_POLL_S = 3.0
RUNTIME_NOTICE_S = 10.0

logger = get_logger(__name__)

START_TIMEOUT_S: Final = 10.0
REAUTH_INTERVAL_S: Final = 60.0
IDLE_LIMIT_S: Final = 60.0
MAX_DISPATCH_FPS: Final = 30.0
POLL_S: Final = 5.0  # with no frame waiting, limits and sign-in are re-checked this often
CHUNK_FRAMES: Final = 100
LIVE_CHARGE_S: Final = 60.0  # live-camera time is charged to the monthly allowances this often
MAX_REJECTED: Final = 50  # consecutive unusable frames before the session is closed
_SUMMARY_SAMPLES: Final = 10_000


class CloseCode(IntEnum):
    NORMAL = 1000
    POLICY = 1008
    BAD_MESSAGE = 4400
    UNAUTHENTICATED = 4401
    FORBIDDEN = 4403
    TIME_LIMIT = 4408
    SESSION_LIMIT = 4429
    UNAVAILABLE = 4503


_ERRORS: Final[dict[str, tuple[CloseCode, str]]] = {
    "unauthenticated": (CloseCode.UNAUTHENTICATED, "Sign in to use live detection."),
    "session_revoked": (CloseCode.UNAUTHENTICATED, "You were signed out. Sign in again."),
    # Deliberately not the HTTP code csrf_failed: only the CSRF middleware produces that, and the
    # frontend retries such requests once (tests/test_csrf_side_effects.py).
    "csrf_invalid": (
        CloseCode.FORBIDDEN,
        "The request could not be verified. Reload the page and try again.",
    ),
    "start_expected": (CloseCode.BAD_MESSAGE, "The session must begin with a start message."),
    "message_invalid": (CloseCode.BAD_MESSAGE, "A message could not be understood."),
    "model_unknown": (CloseCode.BAD_MESSAGE, "This model does not exist."),
    "model_task_mismatch": (CloseCode.BAD_MESSAGE, "Live detection needs a detection model."),
    "model_offline": (
        CloseCode.UNAVAILABLE,
        "No live worker can run this model right now. Start the live worker or pick another.",
    ),
    "status_unavailable": (
        CloseCode.UNAVAILABLE,
        "Worker status could not be read. Try again shortly.",
    ),
    "live_session_limit": (
        CloseCode.SESSION_LIMIT,
        "You already have the maximum number of live sessions open. Stop one first.",
    ),
    "load_failed": (CloseCode.UNAVAILABLE, "The live worker could not load this model."),
    "tracking_unavailable": (
        CloseCode.UNAVAILABLE,
        "The live worker cannot track objects (its ML packages are missing).",
    ),
    "worker_timeout": (CloseCode.UNAVAILABLE, "The live worker did not answer in time."),
    "worker_lost": (CloseCode.UNAVAILABLE, "The live worker restarted. Start a new session."),
    "inference_failed": (CloseCode.UNAVAILABLE, "The model failed on a frame."),
    "too_many_invalid_frames": (CloseCode.BAD_MESSAGE, "Too many frames could not be decoded."),
    "checkpoint_unavailable": (
        CloseCode.UNAVAILABLE,
        "Live model checkpoint unavailable. Restore the approved checkpoint and retry.",
    ),
    "trained_unavailable": (
        CloseCode.UNAVAILABLE,
        "The generated training data is unavailable. Try Detect common objects.",
    ),
    "inference_paused": (CloseCode.UNAVAILABLE, PAUSED_MESSAGE),
    "live_capacity": (
        CloseCode.SESSION_LIMIT,
        "The live camera is at capacity right now. Please try again in a few minutes.",
    ),
    LIVE_ALLOWANCE_USED: (
        CloseCode.TIME_LIMIT,
        "This demo deployment has used its live-camera time for the month. "
        "It resets on the first day of next month (UTC).",
    ),
    LIVE_USER_ALLOWANCE_USED: (
        CloseCode.TIME_LIMIT,
        "You have used your live-camera time for this month. "
        "It resets on the first day of next month (UTC).",
    ),
    "runtime_allowance_used": (CloseCode.TIME_LIMIT, RUNTIME_ALLOWANCE_MESSAGE),
    "session_expired": (CloseCode.TIME_LIMIT, "Live sessions have a time limit. Start a new one."),
    "idle": (CloseCode.TIME_LIMIT, "No frames arrived for a minute, so the session ended."),
}


class LiveError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
        self.close_code, self.message = _ERRORS.get(
            code, (CloseCode.UNAVAILABLE, "Live detection stopped.")
        )


CameraMode = Literal["detect", "match", "trained"]


class StartMessage(BaseModel):
    """``confidence`` is 0.05-0.95 for the registry detector (tracked or not) and 0-1 for a camera
    mode, like the HTTP endpoint's ``threshold``. A camera mode cannot track."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["start"]
    model_key: Annotated[str, Field(min_length=1, max_length=64)]
    confidence: Annotated[float, Field(ge=0, le=1)] = 0.5
    track: bool | None = None
    mode: CameraMode | None = None
    target_fps: Annotated[float, Field(ge=1, le=30)] = 10.0
    csrf: Annotated[str, Field(min_length=1, max_length=128)]

    @model_validator(mode="after")
    def _consistent(self) -> "StartMessage":
        if self.mode is not None:
            if self.track:
                raise ValueError("a camera mode cannot track")
            if self.model_key != DET:
                raise ValueError("camera modes run on the catalogue detector")
            self.track = False
        else:
            if not 0.05 <= self.confidence <= 0.95:
                raise ValueError("confidence must be between 0.05 and 0.95")
            if self.track is None:
                self.track = True
        return self


class ConfigMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["config"]
    confidence: Annotated[float, Field(ge=0, le=1)]


def origin_allowed(headers: Headers, allowed: Sequence[str]) -> bool:
    """Exactly one ``Origin``, one of the configured origins, and not a cross-site fetch."""
    origins = headers.getlist("origin")
    if len(origins) != 1 or origins[0] not in allowed:
        return False
    return headers.get("sec-fetch-site", "").lower() != "cross-site"


def live_catalogue(settings: Settings) -> dict[str, ModelSpec]:
    return live_models(settings)


def choose_worker(model_key: str, reports: Sequence[WorkerReport]) -> WorkerReport | None:
    """A live worker that can serve the model: verified weights and no failed last load.
    Prefers one that has it loaded, then the one with the fewest open sessions."""
    usable = []
    for report in reports:
        model = report.models.get(model_key)
        if report.role != "live" or model is None:
            continue
        if model.weights not in ("verified", "not_required"):
            continue
        if model.error is not None and not model.loaded:
            continue
        usable.append((not model.loaded, report.sessions, report.worker_id, report))
    if not usable:
        return None
    return min(usable, key=lambda entry: entry[:3])[3]


@dataclass(slots=True)
class _Chunk:
    """Frames since the last measurement row."""

    frames: int = 0
    first_sent: float | None = None
    last_reply: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    cpu_ms: float = 0.0
    load_ms: float | None = None
    peak_rss_mb: float | None = None
    accelerator_mb: float | None = None
    per_frame: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Admitted:
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    token_hash: bytes


async def authenticate(
    headers: Headers, resources: AppResources, settings: Settings, session_cookie: str
) -> Admitted | None:
    """The signed-in user and their workspace (a short database session; never held open)."""
    token_hash = session_token_hash_from_cookie(request_cookies(headers).get(session_cookie))
    if token_hash is None:
        return None
    return await authenticate_session(token_hash, resources, settings)


async def authenticate_session(
    token_hash: bytes, resources: AppResources, settings: Settings
) -> Admitted | None:
    """The user and workspace of a session, if it is still valid (cookie or ticket handshake)."""
    async with resources.session_factory() as session:
        service = IdentityService(
            session,
            session_lifetime=settings.session_lifetime,
            idle_timeout=settings.session_idle_timeout,
        )
        user = await service.authenticate(token_hash)
        if user is None:
            return None
        workspace = await service.workspace_of(user.id)
    return Admitted(user_id=user.id, workspace_id=workspace.id, token_hash=token_hash)


class LiveConnection:
    """Runs one accepted WebSocket until it ends; see the module docstring."""

    def __init__(
        self,
        websocket: WebSocket,
        *,
        admitted: Admitted,
        settings: Settings,
        resources: AppResources,
        live: LiveResources,
        csrf_key: bytes,
        session_cookie: str,
        clock: Any = time.monotonic,
    ) -> None:
        self._ws = websocket
        self._admitted = admitted
        self._settings = settings
        self._resources = resources
        self._live = live
        self._csrf_key = csrf_key
        self._session_cookie = session_cookie
        self._clock = clock
        self.session_id = uuid.uuid4()
        self._reply_key = protocol.reply_key(self.session_id)
        self._worker: WorkerReport | None = None
        self._model_key = ""
        self._device = "cpu"
        self._confidence = 0.5
        self._confidence_changed = False
        self._tracking = False
        self._mode: str | None = None
        # Shared between the reader task and the processing loop (one event loop: no locks).
        self._pending: tuple[int, bytes] | None = None
        self._notices: list[dict[str, Any]] = []
        self._wake = asyncio.Event()
        self._stopping = False
        self._disconnected = False
        self._fatal: str | None = None
        self._consecutive_rejected = 0
        self._close_code = CloseCode.NORMAL
        # Statistics.
        self._started = clock()
        self._charged_at: float | None = None  # set when streaming starts (VISIONIQ_LIVE_*BUDGET*)
        self._last_frame_at = clock()
        self._seq = 0
        self.frames = 0
        self.dropped = 0
        self.rejected = 0
        self.measurements = 0
        self._model_ms: collections.deque[float] = collections.deque(maxlen=_SUMMARY_SAMPLES)
        self._server_ms: collections.deque[float] = collections.deque(maxlen=_SUMMARY_SAMPLES)
        self._unique: dict[str, set[int]] = {}
        self._chunk = _Chunk()

    # ── entry point ──────────────────────────────────────────

    async def run(self) -> None:
        reason = "client"
        slot_taken = False
        global_slot = False
        opened = False
        try:
            start = await self._receive_start()
            if self._settings.inference_paused:
                raise LiveError("inference_paused")
            spec = self._check_model(start.model_key)
            if start.mode is not None:
                self._check_mode(start.mode)
                self._mode = start.mode
            await self._check_allowance(0)  # before anything is woken
            self._worker = await self._pick_worker(spec.key)
            slot_taken = await self._acquire_slot()
            if not slot_taken:
                raise LiveError("live_session_limit")
            if self._settings.live_max_sessions_total is not None:
                global_slot = await self._acquire_slot(
                    LIVE_ALL_SESSIONS_KEY, self._settings.live_max_sessions_total
                )
                if not global_slot:
                    raise LiveError("live_capacity")
            self._model_key = spec.key
            self._confidence = start.confidence
            await self._send({"type": "loading", "model_key": spec.key})
            reply = await self._request(
                {
                    "op": protocol.OPEN,
                    "model": spec.key,
                    "confidence": start.confidence,
                    "track": start.track,
                    "fps": start.target_fps,
                    "mode": start.mode,
                },
                wait_s=OPEN_TIMEOUT_S,
            )
            opened = True
            if reply.get("op") != protocol.OPENED:
                raise LiveError(str(reply.get("code") or "load_failed"))
            self._device = "mps" if reply.get("device") == "mps" else "cpu"
            self._tracking = bool(reply.get("tracking"))
            self._chunk.load_ms = _number(reply.get("load_ms"))
            logger.info(
                "live_session_started",
                session_id=str(self.session_id),
                model=spec.key,
                tracking=self._tracking,
                device=self._device,
            )
            await self._send(
                {
                    "type": "ready",
                    "session_id": str(self.session_id),
                    "model_key": spec.key,
                    "model_name": spec.display_name,
                    "device": self._device,
                    "tracking": self._tracking,
                    "load_ms": _number(reply.get("load_ms")),
                    "max_frame_bytes": self._settings.live_max_frame_bytes,
                    "max_frame_pixels": self._settings.live_max_frame_pixels,
                    "max_session_s": self._settings.live_max_session_s,
                    "max_fps": MAX_DISPATCH_FPS,
                    "mode": self._mode,
                }
            )
            self._started = self._clock()
            self._charged_at = self._started
            self._last_frame_at = self._started
            reason = await self._stream()
        except LiveError as exc:
            reason = exc.code
            await self._send_error(exc)
        except WebSocketDisconnect:
            self._disconnected = True
            reason = "disconnected"
        finally:
            if opened:
                await self._close_worker()
            await self._write_measurement()
            await self._charge_final()
            if slot_taken:
                await self._release_slot()
            if global_slot:
                await self._release_slot(LIVE_ALL_SESSIONS_KEY)
            logger.info(
                "live_session_ended",
                session_id=str(self.session_id),
                reason=reason,
                frames=self.frames,
                dropped=self.dropped,
                rejected=self.rejected,
            )
        await self._finish(reason)

    # ── admission ────────────────────────────────────────────

    async def _receive_start(self) -> StartMessage:
        try:
            message = await asyncio.wait_for(self._ws.receive(), timeout=START_TIMEOUT_S)
        except TimeoutError:
            raise LiveError("start_expected") from None
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1000))
        text = message.get("text")
        if text is None:
            raise LiveError("start_expected")
        try:
            start = StartMessage.model_validate_json(text)
        except ValidationError:
            raise LiveError("start_expected") from None
        if not verify_csrf_token(self._csrf_key, self._admitted.token_hash, start.csrf):
            raise LiveError("csrf_invalid")
        return start

    def _check_mode(self, mode: str) -> None:
        """The HTTP endpoint's checks, before any worker is woken or asked."""
        if not available(CLS if mode == "match" else DET):
            raise LiveError("checkpoint_unavailable")
        if mode == "trained" and not installed():
            raise LiveError("trained_unavailable")

    def _check_model(self, key: str) -> ModelSpec:
        spec = live_catalogue(self._settings).get(key)
        if spec is None:
            raise LiveError("model_task_mismatch" if key in TASKS else "model_unknown")
        if spec.task is not Task.DETECTION:
            raise LiveError("model_task_mismatch")
        return spec

    async def _pick_worker(self, key: str) -> WorkerReport:
        worker = await self._find_worker(key)
        if worker is not None:
            return worker
        if not self._settings.ml_on_demand:
            raise LiveError("model_offline")
        # On demand: the runtime may be scaled to zero. Ask for it and wait, telling the browser
        # it is starting (a `loading` message, which also keeps its start-up timer alive).
        deadline = self._clock() + RUNTIME_START_WAIT_S
        next_notice = 0.0
        while self._clock() < deadline:
            now = self._clock()
            if now >= next_notice:
                try:
                    await request_wake_async(
                        self._resources.redis, self._settings.ml_wake_key, self._settings.ml_idle_s
                    )
                except (RedisError, OSError, TimeoutError):
                    raise LiveError("status_unavailable") from None
                await self._send({"type": "loading", "model_key": key, "stage": "starting"})
                next_notice = now + RUNTIME_NOTICE_S
            await asyncio.sleep(RUNTIME_POLL_S)
            worker = await self._find_worker(key)
            if worker is not None:
                return worker
        raise LiveError("model_offline")

    async def _find_worker(self, key: str) -> WorkerReport | None:
        try:
            reports = await read_reports(
                self._resources.redis, max_age_s=report_options(self._settings)["max_age_s"]
            )
        except (RedisError, OSError, TimeoutError):
            raise LiveError("status_unavailable") from None
        return choose_worker(key, reports)

    async def _acquire_slot(self, key: str | None = None, cap: int | None = None) -> bool:
        """A slot in the user's set (default) or in ``key`` with ``cap`` slots."""
        now = time.time()
        limit = self._settings.live_max_session_s
        try:
            taken = await self._live.acquire_slot(
                keys=[key or protocol.users_key(self._admitted.user_id)],
                args=[
                    now,
                    now + limit + 60,
                    cap if cap is not None else self._settings.live_max_sessions_per_user,
                    str(self.session_id),
                    limit + 120,
                ],
            )
        except (RedisError, OSError, TimeoutError):
            raise LiveError("status_unavailable") from None
        return bool(taken)

    async def _release_slot(self, key: str | None = None) -> None:
        try:
            await self._live.redis.zrem(
                key or protocol.users_key(self._admitted.user_id), str(self.session_id)
            )
        except (RedisError, OSError, TimeoutError):
            logger.warning("live_slot_release_failed")  # it expires on its own

    # ── monthly live-camera allowances ───────────────────────

    async def _check_allowance(self, seconds: int) -> None:
        try:
            exhausted = await charge_live(
                self._live.redis, self._settings, self._admitted.user_id, seconds
            )
            runtime_used = await runtime_allowance_used(self._live.redis, self._settings)
        except (RedisError, OSError, TimeoutError):
            raise LiveError("status_unavailable") from None
        if exhausted is not None:
            raise LiveError(exhausted)
        if runtime_used:  # the runtime stops renewing its wake-up: end before it scales in
            raise LiveError("runtime_allowance_used")

    async def _charge_due(self) -> None:
        """Charge whole seconds streamed since the last charge, at most once a minute."""
        if self._charged_at is None:
            return
        elapsed = self._clock() - self._charged_at
        if elapsed < LIVE_CHARGE_S:
            return
        seconds = int(elapsed)
        self._charged_at += seconds
        await self._check_allowance(seconds)

    async def _charge_final(self) -> None:
        if self._charged_at is None:
            return
        seconds = math.ceil(max(0.0, self._clock() - self._charged_at))
        self._charged_at = None
        if seconds:
            with contextlib.suppress(LiveError):  # the session is ending anyway
                await self._check_allowance(seconds)

    # ── worker requests ──────────────────────────────────────

    async def _request(
        self, header: dict[str, Any], payload: bytes = b"", *, wait_s: float
    ) -> dict[str, Any]:
        """Send one request to this session's worker and wait for its reply. Stale replies
        (an earlier frame the API gave up on) are discarded. A camera-mode result's payload is
        decoded into the reply (``detections``, ``embedding``, ``prediction``, ``unconfirmed``)."""
        assert self._worker is not None  # noqa: S101 - chosen before any request
        deadline = time.time() + wait_s
        message = protocol.encode(
            {**header, "session": str(self.session_id), "deadline": deadline}, payload
        )
        redis = self._live.redis
        try:
            queue = protocol.queue_key(self._worker.worker_id)
            async with redis.pipeline(transaction=True) as pipe:
                pipe.lpush(queue, message)
                pipe.expire(queue, 90)
                await pipe.execute()
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise LiveError("worker_timeout")
                item = await cast(
                    Awaitable[list[Any] | None],
                    redis.blpop([self._reply_key], timeout=max(0.01, remaining)),
                )
                if item is None:
                    raise LiveError("worker_timeout")
                reply, body = protocol.decode(_as_bytes(item[1]))
                if "seq" in header and reply.get("seq") != header["seq"]:
                    continue
                if reply.get("op") == protocol.RESULT and reply.get("body_bytes") is not None:
                    if reply["body_bytes"] != len(body):
                        raise protocol.ProtocolError("truncated body")
                    reply.update(protocol.decode_body(body))
                return reply
        except protocol.ProtocolError:
            raise LiveError("worker_lost") from None
        except (RedisError, OSError, TimeoutError):
            raise LiveError("worker_timeout") from None

    async def _close_worker(self) -> None:
        if self._worker is None:
            return
        try:
            queue = protocol.queue_key(self._worker.worker_id)
            async with self._live.redis.pipeline(transaction=True) as pipe:
                pipe.lpush(
                    queue,
                    protocol.encode(
                        {
                            "op": protocol.CLOSE,
                            "session": str(self.session_id),
                            "deadline": time.time() + 60,
                        }
                    ),
                )
                pipe.expire(queue, 90)
                pipe.delete(self._reply_key)
                await pipe.execute()
        except (RedisError, OSError, TimeoutError):
            pass  # the worker forgets idle sessions on its own

    # ── streaming ────────────────────────────────────────────

    async def _stream(self) -> str:
        reader = asyncio.create_task(self._read_loop())
        try:
            return await self._process_loop()
        finally:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reader

    async def _read_loop(self) -> None:
        try:
            while True:
                message = await self._ws.receive()
                if message["type"] == "websocket.disconnect":
                    self._disconnected = True
                    return
                data = message.get("bytes")
                if data is not None:
                    self._on_frame(data)
                else:
                    self._on_text(message.get("text") or "")
                self._wake.set()
        except (WebSocketDisconnect, RuntimeError):
            self._disconnected = True
        finally:
            self._wake.set()

    def _on_frame(self, data: bytes) -> None:
        self._last_frame_at = self._clock()
        try:
            seq, image = protocol.parse_client_frame(data)
        except protocol.ProtocolError:
            self._reject(None, "frame_invalid")
            return
        if len(image) > self._settings.live_max_frame_bytes:
            self._reject(seq, "frame_too_large")
            return
        if not protocol.looks_like_image(image):
            self._reject(seq, "frame_invalid")
            return
        if self._pending is not None:
            self.dropped += 1
        self._pending = (seq, image)

    def _reject(self, seq: int | None, code: str) -> None:
        self.rejected += 1
        self._consecutive_rejected += 1
        self._notices.append({"type": "error", "code": code, "seq": seq, "fatal": False})
        if self._consecutive_rejected >= MAX_REJECTED:
            self._fatal = "too_many_invalid_frames"

    def _on_text(self, text: str) -> None:
        try:
            kind = json.loads(text).get("type") if len(text) <= 4096 else None
        except (ValueError, AttributeError):
            kind = None
        if kind == "stop":
            self._stopping = True
            return
        if kind == "config":
            try:
                config = ConfigMessage.model_validate_json(text)
            except ValidationError:
                config = None
            if config is None or (self._mode is None and not 0.05 <= config.confidence <= 0.95):
                self._notices.append(
                    {"type": "error", "code": "message_invalid", "seq": None, "fatal": False}
                )
                return
            self._confidence = config.confidence
            self._confidence_changed = True
            return
        self._notices.append(
            {"type": "error", "code": "message_invalid", "seq": None, "fatal": False}
        )

    async def _process_loop(self) -> str:
        last_dispatch = -math.inf
        last_auth = self._clock()
        limit = self._settings.live_max_session_s
        while True:
            await self._flush_notices()
            if self._fatal is not None or self._disconnected or self._stopping:
                if self._pending is not None:  # received, never processed: count it
                    self._pending = None
                    self.dropped += 1
                if self._fatal is not None:
                    raise LiveError(self._fatal)
                return "disconnected" if self._disconnected else "client"
            now = self._clock()
            if now - self._started >= limit:
                raise LiveError("session_expired")
            if now - self._last_frame_at >= IDLE_LIMIT_S:
                raise LiveError("idle")
            if now - last_auth >= REAUTH_INTERVAL_S:
                await self._reauthenticate()
                last_auth = now
            await self._charge_due()
            if self._pending is None:
                self._wake.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), timeout=min(POLL_S, IDLE_LIMIT_S))
                continue
            wait = last_dispatch + 1.0 / MAX_DISPATCH_FPS - now
            if wait > 0:
                await asyncio.sleep(wait)
                continue  # a newer frame may have replaced the waiting one
            seq, image = self._pending
            self._pending = None
            last_dispatch = self._clock()
            await self._process(seq, image)

    async def _reauthenticate(self) -> None:
        # The session this socket was admitted with (by cookie or by ticket): the handshake's
        # headers never change, so re-checking its token hash is the same check either way.
        admitted = await authenticate_session(
            self._admitted.token_hash, self._resources, self._settings
        )
        if admitted is None or admitted.user_id != self._admitted.user_id:
            raise LiveError("session_revoked")

    async def _process(self, seq: int, image: bytes) -> None:
        header: dict[str, Any] = {"op": protocol.FRAME, "seq": seq}
        if self._confidence_changed:
            header["confidence"] = self._confidence
            self._confidence_changed = False
        sent = self._clock()
        reply = await self._request(header, image, wait_s=self._settings.live_frame_timeout_s)
        received = self._clock()
        if reply.get("op") == protocol.ERROR:
            code = str(reply.get("code"))
            if code in (protocol.FRAME_INVALID, protocol.FRAME_TOO_LARGE):
                self._reject(seq, code)
                return
            if code == protocol.SESSION_UNKNOWN:
                raise LiveError("worker_lost")
            raise LiveError(code if code in _ERRORS else "inference_failed")
        if reply.get("op") != protocol.RESULT:
            raise LiveError("worker_lost")
        self._consecutive_rejected = 0
        await self._send(self._result(seq, reply, sent, received))
        if self._chunk.frames >= CHUNK_FRAMES:
            await self._write_measurement()

    def _result(
        self, seq: int, reply: dict[str, Any], sent: float, received: float
    ) -> dict[str, Any]:
        pre = _number(reply.get("preprocess_ms")) or 0.0
        inf = _number(reply.get("inference_ms")) or 0.0
        post = _number(reply.get("postprocess_ms")) or 0.0
        model_ms = pre + inf + post
        server_ms = (received - sent) * 1000
        worker_ms = _number(reply.get("worker_ms")) or 0.0
        detections = [d for d in reply.get("detections") or [] if isinstance(d, dict)]
        counts = Counter(str(d.get("label")) for d in detections)
        for d in detections:
            track_id = d.get("track_id")
            if isinstance(track_id, int):
                self._unique.setdefault(str(d.get("label")), set()).add(track_id)
        self.frames += 1
        self._model_ms.append(model_ms)
        self._server_ms.append(server_ms)
        chunk = self._chunk
        if chunk.first_sent is None:
            chunk.first_sent = sent
        chunk.last_reply = received
        chunk.frames += 1
        chunk.preprocess_ms += pre
        chunk.inference_ms += inf
        chunk.postprocess_ms += post
        chunk.cpu_ms += _number(reply.get("cpu_ms")) or 0.0
        chunk.per_frame.append(model_ms)
        load_ms = _number(reply.get("load_ms"))
        if load_ms is not None:
            chunk.load_ms = load_ms
        rss = _number(reply.get("rss_mb"))
        if rss is not None:
            chunk.peak_rss_mb = max(rss, chunk.peak_rss_mb or 0.0)
        chunk.accelerator_mb = _number(reply.get("accelerator_mb"))
        return {
            "type": "result",
            "seq": seq,
            "width": reply.get("width"),
            "height": reply.get("height"),
            "detections": detections,
            "counts": dict(counts),
            "unique": {k: len(v) for k, v in self._unique.items()} if self._tracking else None,
            "timings": {
                "decode_ms": _number(reply.get("decode_ms")),
                "preprocess_ms": pre,
                "inference_ms": inf,
                "postprocess_ms": post,
                "model_ms": model_ms,
                "worker_ms": worker_ms,
                "server_ms": server_ms,
                "queue_ms": max(0.0, server_ms - worker_ms),
            },
            "frames": self.frames,
            "dropped": self.dropped,
            "rejected": self.rejected,
            **self._mode_fields(reply),
        }

    def _mode_fields(self, reply: dict[str, Any]) -> dict[str, Any]:
        """A camera mode's extra results, exactly as the HTTP endpoint returns them."""
        if self._mode is None:
            return {}
        fields: dict[str, Any] = {}
        embedding = reply.get("embedding")
        if isinstance(embedding, list):
            fields["embedding"] = embedding
        prediction = reply.get("prediction")
        if isinstance(prediction, dict):
            fields["prediction"] = prediction
        unconfirmed = reply.get("unconfirmed")
        if isinstance(unconfirmed, int) and not isinstance(unconfirmed, bool):
            fields["unconfirmed"] = unconfirmed
        return fields

    # ── measurements ─────────────────────────────────────────

    async def _write_measurement(self) -> None:
        chunk = self._chunk
        if chunk.frames == 0 or not self._model_key:
            return
        self._chunk = _Chunk()
        frames = chunk.frames
        wall_ms = max(0.0, (chunk.last_reply - (chunk.first_sent or chunk.last_reply)) * 1000)
        p95 = (
            statistics.quantiles(chunk.per_frame, n=20, method="inclusive")[18]
            if frames > 1
            else None
        )
        row = {
            "workspace_id": self._admitted.workspace_id,
            "job_id": None,
            "source": "live",
            "task": _MODE_TASKS.get(self._mode or "", Task.DETECTION.value),
            "model_key": CLS if self._mode == "match" else self._model_key,
            "device": self._device,
            "frames": frames,
            "wall_ms": wall_ms,
            "preprocess_ms": chunk.preprocess_ms / frames,
            "inference_ms": chunk.inference_ms / frames,
            "postprocess_ms": chunk.postprocess_ms / frames,
            "p95_ms": p95,
            "load_ms": chunk.load_ms,
            "cpu_ms": chunk.cpu_ms,
            "peak_rss_mb": chunk.peak_rss_mb,
            "accelerator_mb": chunk.accelerator_mb,
        }
        try:
            async with self._resources.session_factory() as session:
                await session.execute(insert(PerformanceMeasurement), [row])
                await session.commit()
            self.measurements += 1
        except DBAPIError as exc:
            logger.warning("live_measurement_failed", error_type=type(exc).__name__)

    # ── messages to the client ───────────────────────────────

    async def _send(self, message: dict[str, Any]) -> None:
        if self._disconnected or self._ws.application_state is not WebSocketState.CONNECTED:
            return
        try:
            await self._ws.send_text(json.dumps(message, separators=(",", ":")))
        except (WebSocketDisconnect, RuntimeError):
            self._disconnected = True

    async def _flush_notices(self) -> None:
        while self._notices:
            await self._send(self._notices.pop(0))

    async def _send_error(self, exc: LiveError) -> None:
        await self._send({"type": "error", "code": exc.code, "message": exc.message, "fatal": True})
        self._close_code = exc.close_code

    def summary(self, reason: str) -> dict[str, Any]:
        model = list(self._model_ms)
        server = list(self._server_ms)
        return {
            "type": "stopped",
            "reason": reason,
            "frames": self.frames,
            "dropped": self.dropped,
            "rejected": self.rejected,
            "duration_s": round(self._clock() - self._started, 3),
            "mean_model_ms": statistics.fmean(model) if model else None,
            "p95_model_ms": _p95(model),
            "mean_server_ms": statistics.fmean(server) if server else None,
            "p95_server_ms": _p95(server),
            "unique": {k: len(v) for k, v in self._unique.items()} if self._tracking else None,
            "measurements": self.measurements,
        }

    async def _finish(self, reason: str) -> None:
        await self._send(self.summary(reason))
        if not self._disconnected and self._ws.application_state is WebSocketState.CONNECTED:
            with contextlib.suppress(RuntimeError):
                await self._ws.close(code=int(self._close_code))


# The measurement tasks of the HTTP endpoint, per camera mode.
_MODE_TASKS: Final = {"detect": "detection", "match": "item_match", "trained": "trained_detection"}


def _as_bytes(value: bytes | str) -> bytes:
    return value if isinstance(value, bytes) else value.encode()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _p95(values: list[float]) -> float | None:
    if len(values) < 2:
        return values[0] if values else None
    return statistics.quantiles(values, n=20, method="inclusive")[18]


async def reject(websocket: WebSocket, code: str) -> None:
    """Accepted, then closed at once with the error (the browser can read the reason)."""
    error = LiveError(code)
    await websocket.send_text(
        json.dumps({"type": "error", "code": code, "message": error.message, "fatal": True})
    )
    await websocket.close(code=int(error.close_code))
