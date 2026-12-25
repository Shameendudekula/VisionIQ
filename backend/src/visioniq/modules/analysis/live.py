import asyncio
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

from visioniq.api.deps import DbSessionDep, ResourcesDep
from visioniq.core.security.cookies import no_store
from visioniq.ml.catalogue import CLS, DET, FILES, TASKS, available
from visioniq.ml.generated_items import LABELS, installed
from visioniq.modules.identity.dependencies import CurrentUserDep, CurrentWorkspaceDep
from visioniq.modules.media.library import jpeg
from visioniq.modules.performance.models import PerformanceMeasurement

router = APIRouter(tags=["model catalogue and live"])
Json = dict[str, Any]


@router.get("/models")
async def models(resources: ResourcesDep, user: CurrentUserDep) -> list[Json]:
    raw = await resources.redis.get("visioniq:inference-runtime")
    runtime = json.loads(raw) if raw else {}
    compatible = bool(runtime.get("pillow") and runtime.get("numpy"))
    torch_ok = (
        compatible
        and runtime.get("torch", "").split("+")[0] == "2.9.0"
        and runtime.get("torchvision", "").split("+")[0] == "0.24.0"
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
    threshold: float = Query(ge=0, le=1),
    mode: Literal["detect", "match", "trained"] = "detect",
) -> Json:
    start = time.monotonic()
    client = resources.redis
    no_store(response)
    model_key = CLS if mode == "match" else DET
    if not available(model_key):
        raise HTTPException(409, "Live model checkpoint unavailable")
    if mode == "trained" and not installed():
        raise HTTPException(409, "Generated training data unavailable")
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
        while time.monotonic() - start < 38:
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
            await asyncio.sleep(0.012)
        raise HTTPException(503, "Live worker timed out")
    finally:
        await client.delete("frame:" + token)
        if await lock.owned():
            await lock.release()
