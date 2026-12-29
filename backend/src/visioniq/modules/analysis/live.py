import io
import json
import time
import uuid
from collections.abc import Awaitable
from typing import Any, Literal, cast

from fastapi import APIRouter, HTTPException, Query, Request, Response, UploadFile
from kombu.exceptions import OperationalError
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from visioniq.api.deps import DbSessionDep, ResourcesDep, SettingsDep
from visioniq.core.errors import ModelUnavailableError
from visioniq.core.limits import (
    InferencePausedError,
    LiveTransportError,
    check_runtime_allowance,
)
from visioniq.core.security.cookies import no_store
from visioniq.ml.catalogue import (
    CLS,
    DET,
    FILES,
    TASKS,
    TORCH_VERSION,
    TORCHVISION_VERSION,
    available,
)
from visioniq.ml.generated_items import LABELS, installed
from visioniq.modules.identity.dependencies import CurrentUserDep, CurrentWorkspaceDep
from visioniq.modules.media.library import jpeg
from visioniq.modules.performance.models import PerformanceMeasurement

router = APIRouter(tags=["model catalogue and live"])
READY_PREFIX = "ready:"  # visioniq.worker.live pushes here once result:<token> is stored
Json = dict[str, Any]


@router.get("/models")
async def models(
    resources: ResourcesDep, user: CurrentUserDep, settings: SettingsDep
) -> list[Json]:
    raw = await resources.redis.get("visioniq:inference-runtime")
    if raw is None and settings.ml_on_demand:
        # Scaled to zero: the runtime's last published packages (visioniq.worker.live).
        raw = await resources.redis.get("visioniq:inference-runtime:snapshot")
    runtime = json.loads(raw) if raw else {}
    compatible = bool(runtime.get("pillow") and runtime.get("numpy"))
    torch_ok = (
        compatible
        and runtime.get("torch", "").split("+")[0] == TORCH_VERSION
        and runtime.get("torchvision", "").split("+")[0] == TORCHVISION_VERSION
    )
    return [
        dict(
            id=k,
            task=t,
            available=available(k)
            and (torch_ok if t in ("classification", "detection") else compatible),
            trained_labels=list(LABELS) if k == DET and installed() else None,
            weights_cached=available(k) if t in ("classification", "detection") else None,
            packages=runtime,
            weights=FILES.get(CLS if k == "resnet50-flip" else k),
            runtime="torchvision 0.24 · CPU"
            if t in ("classification", "detection")
            else "NumPy / Pillow · CPU",
            version="COCO V1" if k == DET else "ImageNet V2" if t == "classification" else "v1",
            licence_note="Local evaluation only. Review training data and weight terms."
            if t in ("classification", "detection")
            else "No pretrained weights",
        )
        for k, t in TASKS.items()
    ]


@router.post("/live")
async def capture(
    request: Request,
    response: Response,
    resources: ResourcesDep,
    user: CurrentUserDep,
    file: UploadFile,
    scope: CurrentWorkspaceDep,
    db: DbSessionDep,
    settings: SettingsDep,
    threshold: float = Query(ge=0, le=1),
    mode: Literal["detect", "match", "trained"] = "detect",
) -> Json:
    start = time.monotonic()
    client = resources.redis
    no_store(response)
    if not settings.live_http_enabled:
        raise LiveTransportError
    if settings.inference_paused:
        raise InferencePausedError
    await check_runtime_allowance(client, settings)
    model_key = CLS if mode == "match" else DET
    if not available(model_key):
        raise ModelUnavailableError("Live model checkpoint unavailable")
    if mode == "trained" and not installed():
        raise ModelUnavailableError("Generated training data unavailable")
    key = "live:" + str(user.user.id)
    # Token bucket allows small bursts with a bounded sustained compute budget.
    allowed = await cast(
        Awaitable[int],
        client.eval(
            """
local t=redis.call('TIME')
local now=tonumber(t[1])+tonumber(t[2])/1000000
local old=redis.call('HMGET',KEYS[1],'left','last')
local tokens=math.min(4,tonumber(old[1] or 4)+math.max(0,now-tonumber(old[2] or now))*8)
if tokens<1 then return 0 end
redis.call('HSET',KEYS[1],'left',tokens-1,'last',now)
redis.call('EXPIRE',KEYS[1],5)
return 1
""",
            1,
            key + ":budget",
        ),
    )
    if not allowed:
        raise HTTPException(429, "Frame rate exceeded")
    lock = client.lock(key, timeout=45, blocking=False)
    if not await lock.acquire():
        raise HTTPException(429, "Frame in progress")
    token = uuid.uuid4().hex
    try:
        if await cast(Awaitable[int], client.llen("live")) >= 4:
            raise HTTPException(503, "Camera queue busy")

        def encode() -> bytes:
            buf = io.BytesIO()
            jpeg(file, 640 * 480).save(buf, "JPEG", quality=88)
            return buf.getvalue()

        await client.set("frame:" + token, await run_in_threadpool(encode), ex=10)
        try:
            await run_in_threadpool(
                request.app.state.analysis_queue.app.send_task,
                "visioniq.frame",
                args=[token, threshold, mode] if mode != "detect" else [token, threshold],
                queue="live",
                retry=False,
                expires=10,
            )
        except (OperationalError, RedisError, OSError) as exc:
            raise HTTPException(503, "Camera queue unavailable") from exc
        # The worker stores the result, then pushes a ready signal: wait on the signal with a
        # blocking pop (one command) instead of polling the result key every few milliseconds.
        slice_s = max(0.1, min(1.0, settings.health_check_timeout_s / 2))
        while (remaining := 38 - (time.monotonic() - start)) > 0:
            raw = await client.getdel("result:" + token)
            if raw:
                result: Json = json.loads(raw)
                if result.get("failed"):
                    raise HTTPException(503, "Live inference failed")
                db.add(
                    PerformanceMeasurement(
                        workspace_id=scope.workspace_id,
                        source="live",
                        task={
                            "match": "item_match",
                            "trained": "trained_detection",
                            "detect": "detection",
                        }[mode],
                        model_key=model_key,
                        device="cpu",
                        frames=1,
                        wall_ms=(time.monotonic() - start) * 1000,
                        preprocess_ms=result["pre_ms"],
                        inference_ms=result["inference_ms"],
                        postprocess_ms=result["post_ms"],
                        cpu_ms=result.get("cpu_ms"),
                        peak_rss_mb=result.get("peak_rss_mb"),
                    )
                )
                await db.commit()
                result["server_ms"] = (time.monotonic() - start) * 1000
                return result
            await cast(
                Awaitable[Any],
                client.blpop([READY_PREFIX + token], timeout=min(slice_s, remaining)),
            )
        raise HTTPException(503, "Live worker timed out")
    finally:
        await client.delete("frame:" + token, READY_PREFIX + token)
        if await lock.owned():
            await lock.release()
