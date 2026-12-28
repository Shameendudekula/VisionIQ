import io
import json
import threading
import uuid
from importlib.metadata import PackageNotFoundError, version
from time import monotonic, process_time, sleep, time
from typing import Any, cast

from celery.signals import heartbeat_sent, worker_ready
from PIL import Image
from redis import Redis
from redis.exceptions import RedisError

from visioniq.core.config import get_worker_settings
from visioniq.core.logging import get_logger
from visioniq.ml.catalogue import (
    CLS,
    DET,
    FILES,
    TASKS,
    TORCH_VERSION,
    TORCHVISION_VERSION,
    available,
    checkpoint,
)
from visioniq.modules.model_catalog.status import (
    SNAPSHOT_PREFIX,
    ModelReport,
    WorkerReport,
    report_key,
    report_ttl_s,
    snapshot_of,
    worker_id,
)
from visioniq.worker.app import celery_app
from visioniq.worker.wake import touch_activity


@celery_app.task(name="visioniq.frame", ignore_result=True, time_limit=35)
def frame(token: str, threshold: float, mode: str = "detect") -> None:
    from visioniq.ml.live_checks import detect_frame

    token = uuid.UUID(token).hex
    client = _client()  # pooled per process: no connection set-up per frame
    blob = cast(bytes | None, client.getdel("frame:" + token))
    if not blob:
        return
    try:
        cpu = process_time()
        image = Image.open(io.BytesIO(blob), formats=["JPEG"]).convert("RGB")
        if mode == "match":
            from visioniq.ml.item_features import describe_crop

            result = describe_crop(image)
        elif mode == "trained":
            from visioniq.ml.generated_items import detect_trained

            result = detect_trained(image, threshold)
        elif mode == "detect":
            result, times = detect_frame(image, threshold)
            result.update(times)
        else:
            raise ValueError("Invalid live mode")
        import resource
        import sys

        result["cpu_ms"] = (process_time() - cpu) * 1000
        result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1048576 if sys.platform == "darwin" else 1024
        )
    except Exception as exc:
        get_logger(__name__).error("camera_failed", error_type=type(exc).__name__)
        result = {"failed": True}
    pipe = client.pipeline(transaction=False)
    pipe.set("result:" + token, json.dumps(result), ex=10)
    pipe.rpush("ready:" + token, "1")  # wakes the API's blocking pop (modules/analysis/live.py)
    pipe.expire("ready:" + token, 10)
    pipe.execute()
    touch_activity()


# The worker publishes package metadata without initializing torch before fork.
# A short lease prevents a stopped worker from advertising stale capabilities.
# Reports go out every VISIONIQ_WORKER_REPORT_INTERVAL_S (8 s by default): on Celery's heartbeat
# signal, or, in quiet mode (no heartbeats), from a timer thread in the worker's main process.
RUNTIME_KEY = "visioniq:inference-runtime"
_capabilities: dict[str, str] = {}
_last_update = 0.0
_started = time()
_role = ""
_redis: Redis | None = None
_snapshots: dict[str, str] = {}  # what this process last wrote per snapshot key
_timer: threading.Thread | None = None


def _client() -> Redis:
    global _redis
    if _redis is None:  # one connection pool per process (redis-py resets it after a fork)
        _redis = Redis.from_url(str(get_worker_settings().redis_url), socket_timeout=2)
    return _redis


def _snapshot(redis: Redis, key: str, payload: str) -> None:
    """On-demand mode: keep the latest capabilities without expiry, written only on change."""
    if _snapshots.get(key) != payload:
        redis.set(key, payload)
        _snapshots[key] = payload


def advertise(**_: Any) -> None:
    global _last_update
    settings = get_worker_settings()
    interval = settings.worker_report_interval_s
    if not _capabilities or monotonic() - _last_update < interval:
        return
    ttl = report_ttl_s(interval)
    try:
        redis = _client()
        if _role == "jobs":
            redis.set(RUNTIME_KEY, json.dumps(_capabilities), ex=ttl)
            if settings.ml_on_demand:
                _snapshot(redis, RUNTIME_KEY + ":snapshot", json.dumps(_capabilities))
        models = {}
        for key in TASKS:
            if _role == "frame" and key not in (DET, CLS):
                continue
            base = CLS if key == "resnet50-flip" else key
            state = "not_required"
            if base in FILES:
                state = (
                    "verified"
                    if available(base)
                    else "checksum_mismatch"
                    if checkpoint(base).is_file()
                    else "missing"
                )
            supported = bool(_capabilities["numpy"] and _capabilities["pillow"])
            if base in FILES:
                supported = (
                    supported
                    and _capabilities["torch"].split("+")[0] == TORCH_VERSION
                    and _capabilities["torchvision"].split("+")[0] == TORCHVISION_VERSION
                )
            models[key] = ModelReport(
                weights=state, error=None if supported else "incompatible_runtime"
            )
        report = WorkerReport(
            version=1,
            worker_id=worker_id(_role),
            role=_role,
            device="cpu",
            framework=_capabilities,
            started_at=_started,
            reported_at=time(),
            models=models,
        )
        redis.set(report_key(report.worker_id), report.model_dump_json(), ex=ttl)
        if settings.ml_on_demand:
            _snapshot(redis, SNAPSHOT_PREFIX + _role, snapshot_of(report))
        _last_update = monotonic()
    except RedisError:
        get_logger(__name__).warning("Worker capability update unavailable")


def detect_runtime(sender: Any, **_: Any) -> None:
    global _role
    queues = {q.name for q in sender.task_consumer.queues}
    _role = "frame" if "live" in queues else "jobs"
    if not queues.intersection({"default", "live"}):
        return
    for package in ("torch", "torchvision", "pillow", "numpy"):
        try:
            _capabilities[package] = version(package)
        except PackageNotFoundError:
            _capabilities[package] = ""
    advertise()
    if get_worker_settings().celery_quiet:
        _start_timer()


def _start_timer() -> None:
    """Quiet mode sends no Celery heartbeats, so reports come from a daemon thread."""
    global _timer
    if _timer is not None:
        return
    interval = get_worker_settings().worker_report_interval_s

    def loop() -> None:
        while True:
            sleep(interval)
            advertise()

    _timer = threading.Thread(target=loop, name="visioniq-advertise", daemon=True)
    _timer.start()


worker_ready.connect(detect_runtime)
heartbeat_sent.connect(advertise)
