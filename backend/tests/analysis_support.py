"""Support for the analysis job tests (B9): a workspace with one stored image in visioniq_test, a
temporary media root, synchronous sessions (as the worker uses) and a scriptable detector.

The scriptable detector wraps the fake detector: it can block on an event (to hold a stage open
while the watchdog, the reaper or a cancellation acts), sleep, raise, or run a hook inside the
stage, and it counts its calls so tests can prove a job ran exactly once.
"""

import hashlib
import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from tests import media_support as ms
from tests.conftest import TEST_DATABASE_URL, assert_is_test_database
from visioniq.ml.devices import Device
from visioniq.ml.manager import ModelManager
from visioniq.ml.types import DetectionOutput, InferenceParams, ModelSpec
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY, FAKE_SPEC, FakeDetector
from visioniq.modules.analysis.models import AnalysisJob, Detection
from visioniq.modules.analysis.runner import JobRunner
from visioniq.storage.keys import media_original_key
from visioniq.storage.local import LocalStorage

ARGON2ID_HASH = "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHRzYWx0$c29tZWhhc2hlZHZhbHVlZm9ydGVzdHM"


@dataclass
class World:
    engine: Engine
    sessions: sessionmaker[Session]
    storage: LocalStorage
    root: Path
    workspace_id: uuid.UUID
    media_id: uuid.UUID
    image_size: tuple[int, int] = (120, 80)

    def sql(self, statement: str, **params: Any) -> list[Any]:
        with self.engine.begin() as connection:
            result = connection.execute(text(statement), params)
            return list(result.all()) if result.returns_rows else []

    def job(self, job_id: uuid.UUID) -> AnalysisJob | None:
        with self.sessions() as session:
            return session.scalar(
                select(AnalysisJob)
                .where(AnalysisJob.id == job_id)
                .execution_options(populate_existing=True)
            )

    def detections(self, job_id: uuid.UUID) -> list[Detection]:
        with self.sessions() as session:
            return list(
                session.scalars(
                    select(Detection).where(Detection.job_id == job_id).order_by(Detection.ordinal)
                )
            )

    def insert_job(
        self,
        *,
        model_key: str = FAKE_MODEL_KEY,
        params: dict[str, Any] | None = None,
        media_id: uuid.UUID | None = None,
        created_ago_s: int = 0,
    ) -> uuid.UUID:
        job_id = uuid.uuid4()
        self.sql(
            "INSERT INTO analysis_jobs (id, workspace_id, media_asset_id, task, model_key, status, "
            "params, created_at) VALUES (:id, :ws, :media, 'detection', :model, 'queued', "
            "CAST(:params AS jsonb), now() - make_interval(secs => :ago))",
            id=job_id,
            ws=self.workspace_id,
            media=media_id or self.media_id,
            model=model_key,
            params=json.dumps(params or {"confidence": 0.5}),
            ago=created_ago_s,
        )
        return job_id


def create_world(tmp_path: Path, *, image: bytes | None = None) -> World:
    assert_is_test_database(TEST_DATABASE_URL)
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    sessions = sessionmaker(engine, expire_on_commit=False, autoflush=False)
    root = tmp_path / "media"
    root.mkdir()
    storage = LocalStorage(root, min_free_bytes=0)
    user_id, workspace_id, media_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    data = image if image is not None else ms.png(size=(120, 80))
    key = media_original_key(workspace_id, media_id, "png")
    storage.write(key, [data], max_bytes=len(data) + 1)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (id, email, password_hash, display_name, email_verified_at) "
                "VALUES (:id, :email, :hash, 'Jobs', now())"
            ),
            {"id": user_id, "email": f"{user_id}@example.com", "hash": ARGON2ID_HASH},
        )
        connection.execute(
            text("INSERT INTO workspaces (id, owner_id, name) VALUES (:id, :owner, 'Personal')"),
            {"id": workspace_id, "owner": user_id},
        )
        connection.execute(
            text(
                "INSERT INTO media_assets (id, workspace_id, storage_key, content_type, "
                "size_bytes, sha256, width, height, display_name) VALUES (:id, :ws, :key, "
                "'image/png', :size, :sha, 120, 80, 'image.png')"
            ),
            {
                "id": media_id,
                "ws": workspace_id,
                "key": str(key),
                "size": len(data),
                "sha": hashlib.sha256(data).digest(),
            },
        )
    return World(engine, sessions, storage, root, workspace_id, media_id)


@dataclass
class Script:
    """What the scripted detector does inside its stage."""

    block: threading.Event | None = None  # wait for this before returning
    entered: threading.Event = field(default_factory=threading.Event)  # set when the stage starts
    delay_s: float = 0.0
    error: BaseException | None = None
    hook: Callable[[], None] | None = None
    calls: list[float] = field(default_factory=list)


class ScriptedDetector(FakeDetector):
    def __init__(self, spec: ModelSpec, script: Script) -> None:
        super().__init__(spec)
        self.script = script

    def predict(self, images: Sequence[Any], params: InferenceParams) -> list[DetectionOutput]:
        self.script.calls.append(time.monotonic())
        self.script.entered.set()
        if self.script.hook is not None:
            self.script.hook()
        if self.script.block is not None:
            self.script.block.wait(timeout=30)
        if self.script.delay_s:
            time.sleep(self.script.delay_s)
        if self.script.error is not None:
            raise self.script.error
        return super().predict(images, params)


def make_runner(
    world: World,
    script: Script | None = None,
    *,
    deadline_s: int = 60,
    heartbeat_interval_s: float = 15.0,
    device: Device = "cpu",
    watchdog: bool = True,
) -> JobRunner:
    current = script or Script()
    models = ModelManager(
        {FAKE_MODEL_KEY: FAKE_SPEC}, lambda spec: ScriptedDetector(spec, current), max_loaded=1
    )
    return JobRunner(
        world.sessions,
        world.storage,
        models,
        deadline_s=deadline_s,
        max_image_bytes=20 * 1024 * 1024,
        max_image_pixels=40_000_000,
        device=device,
        heartbeat_interval_s=heartbeat_interval_s,
        watchdog_enabled=watchdog,
    )


def wait_for(
    condition: Callable[[], bool], *, timeout_s: float = 10.0, interval_s: float = 0.05
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(interval_s)
    return condition()


# The fake detector's three boxes on a 120 x 80 image, at the default threshold (0.5): the dog
# (score 0.30) is filtered out.
EXPECTED_AT_DEFAULT = [("person", 0.92), ("car", 0.61)]
