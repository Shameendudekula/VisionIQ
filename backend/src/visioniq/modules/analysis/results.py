"""Owner-scoped exports and non-destructive detection overlays."""

import csv
import io
import json
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw, ImageOps
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from visioniq.api.deps import DbSessionDep
from visioniq.core.errors import AppError, NotFoundError
from visioniq.modules.analysis.dependencies import AnalysisServiceDep
from visioniq.modules.analysis.jobs import find
from visioniq.modules.analysis.models import AnalysisJob, Detection
from visioniq.modules.analysis.schemas import AnalysisItem, CreateAnalysisRequest, DetectionItem
from visioniq.modules.analysis.service import _csv_cell
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep
from visioniq.modules.media.dependencies import MediaResourcesDep
from visioniq.modules.media.models import MediaAsset
from visioniq.storage.keys import StorageKey

router = APIRouter(prefix="/analyses", tags=["results"])


class ResultNotReadyError(AppError):
    status_code = 409
    code = "result_not_ready"
    message = "Wait for a successful analysis."


async def boxes(db: DbSessionDep, job: AnalysisJob) -> list[DetectionItem]:
    if job.status != "succeeded":
        raise ResultNotReadyError
    return [
        DetectionItem.of(d)
        for d in await db.scalars(
            select(Detection).where(Detection.job_id == job.id).order_by(Detection.ordinal)
        )
    ]


def headers(name: str, download: bool = True) -> dict[str, str]:
    kind = "attachment" if download else "inline"
    return {
        "Content-Disposition": f'{kind}; filename="{name}"',
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    }


@router.get("/{jid}/export")
async def export(
    jid: UUID,
    scope: CurrentWorkspaceDep,
    db: DbSessionDep,
    format: Literal["json", "csv"] = "json",
    table: str | None = None,
) -> Response:
    job = await find(db, scope, jid)
    items = await boxes(db, job)
    results = dict(job.result or {})
    if job.task == "detection":
        results["detections"] = [d.model_dump() for d in items]
    if format == "json":
        return JSONResponse(
            dict(
                format="visioniq-analysis-export",
                analysis=AnalysisItem.of(job).model_dump(mode="json"),
                results=results,
            ),
            headers=headers(f"{jid}.json"),
        )
    tables = {
        k: v
        for k, v in results.items()
        if isinstance(v, list) and all(isinstance(row, dict) for row in v)
    }
    name = table or next(iter(tables), "")
    if name not in tables:
        raise NotFoundError
    rows = tables[name]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if not fields and name == "detections":
        fields = list(DetectionItem.model_fields)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([_csv_cell(k) for k in fields])
    for row in rows:
        writer.writerow(
            [
                _csv_cell(
                    json.dumps(row[k]) if isinstance(row.get(k), (list, dict)) else row.get(k)
                )
                for k in fields
            ]
        )
    return Response(buf.getvalue(), media_type="text/csv", headers=headers(f"{jid}.csv"))


@router.get("/{jid}/annotated")
async def annotated(
    jid: UUID,
    scope: CurrentWorkspaceDep,
    db: DbSessionDep,
    media: MediaResourcesDep,
    format: Literal["png", "jpeg"] = "png",
    download: bool = False,
    hide: Annotated[str, Query(max_length=512, pattern=r"^(?:[0-9]+(?:,[0-9]+)*)?$")] = "",
    min_confidence: Annotated[float, Query(ge=0, le=1)] = 0,
    opacity: Annotated[float, Query(ge=0, le=1)] = 1,
) -> Response:
    job = await find(db, scope, jid)
    items = await boxes(db, job)
    if job.task != "detection":
        raise NotFoundError
    hidden = {int(x) for x in hide.split(",") if x}
    key = await db.scalar(
        select(MediaAsset.storage_key).where(
            scope.where(MediaAsset.workspace_id), MediaAsset.id == job.media_asset_id
        )
    )
    if key is None:
        raise NotFoundError
    stored = StorageKey(key)

    def render() -> bytes:
        with media.storage.open(stored) as source, Image.open(source) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")
        out = original.copy()
        draw = ImageDraw.Draw(out)
        for box in items:
            if box.class_id in hidden or box.confidence < min_confidence:
                continue
            draw.rectangle((box.x1, box.y1, box.x2, box.y2), outline="#00ffbb", width=2)
            draw.text(
                (box.x1, box.y1),
                f"{box.class_name} {box.confidence:.2f}",
                stroke_width=1,
                stroke_fill="black",
            )
        buf = io.BytesIO()
        Image.blend(original, out, opacity).save(buf, format.upper())
        return buf.getvalue()

    return Response(
        await run_in_threadpool(render),
        media_type=f"image/{format}",
        headers=headers(f"{jid}.{format}", download),
    )


@router.get("/{jid}/artifacts")
async def artifacts(
    jid: UUID, scope: CurrentWorkspaceDep, db: DbSessionDep, response: Response
) -> dict[str, Any]:
    job = await find(db, scope, jid)
    response.headers["Cache-Control"] = "private, no-store"
    return {
        "items": [
            {
                "kind": "annotated",
                "content_type": job.artifact_type,
                "url": f"/api/v1/jobs/{jid}/annotated",
            }
        ]
        if job.artifact_type
        else []
    }


@router.post("/{jid}/retry", status_code=202)
async def retry(
    jid: UUID, scope: CurrentWorkspaceDep, service: AnalysisServiceDep, response: Response
) -> AnalysisItem:
    job = await service.get(scope, str(jid))
    if job.profile_id is not None:
        raise HTTPException(409, "Use the profile to submit again")
    if job.status not in {"failed", "succeeded", "cancelled"} or "model_name" in job.params:
        raise HTTPException(409)
    body = CreateAnalysisRequest.model_validate(
        dict(media_id=job.media_asset_id, task=job.task, model_key=job.model_key, params=job.params)
    )
    again = await service.submit(scope, body, retry_of_id=job.id)
    response.headers.update(
        {"Location": f"/api/v1/analyses/{again.id}", "Cache-Control": "private, no-store"}
    )
    return AnalysisItem.of(again)
