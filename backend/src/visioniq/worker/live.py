import io
import json
import uuid
from importlib.metadata import PackageNotFoundError, version
from time import monotonic, process_time, time
from typing import Any

from celery.signals import heartbeat_sent, worker_ready
from PIL import Image
from redis import Redis
from redis.exceptions import RedisError

from visioniq.core.config import get_worker_settings
from visioniq.core.logging import get_logger
from visioniq.ml.catalogue import CLS, DET, FILES, TASKS, available, checkpoint
from visioniq.modules.model_catalog.status import ModelReport, WorkerReport, report_key, worker_id
from visioniq.worker.app import celery_app


@celery_app.task(name="visioniq.frame", ignore_result=True, time_limit=35)
def frame(token: str, threshold: float, mode: str = "detect") -> None:
    from visioniq.ml.live_checks import detect_frame

    token = uuid.UUID(token).hex
    with Redis.from_url(str(get_worker_settings().redis_url), socket_timeout=2) as client:
        blob = client.getdel("frame:" + token)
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
        client.set("result:" + token, json.dumps(result), ex=10)


# The worker publishes package metadata without initializing torch before fork.
# A short lease prevents a stopped worker from advertising stale capabilities.
_capabilities: dict[str, str] = {}
_last_update = 0.0
_started = time()
_role = ""


def advertise(**_: Any) -> None:
    global _last_update
    if not _capabilities or monotonic() - _last_update < 8:
        return
    try:
        redis = Redis.from_url(str(get_worker_settings().redis_url), socket_timeout=1)
        if _role == "jobs":
            redis.set("visioniq:inference-runtime", json.dumps(_capabilities), ex=30)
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
                    and _capabilities["torch"].split("+")[0] == "2.9.0"
                    and _capabilities["torchvision"].split("+")[0] == "0.24.0"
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
        redis.set(report_key(report.worker_id), report.model_dump_json(), ex=30)
        redis.close()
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


worker_ready.connect(detect_runtime)
heartbeat_sent.connect(advertise)
