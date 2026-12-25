"""``/api/v1/analyses`` against the real app (visioniq_test, Redis DB 15, a temporary media root),
with two users. The broker is replaced by a recording queue at the API's boundary
(``app.state.analysis_queue``); the real broker is exercised in test_analysis_celery.py.
"""

import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from redis import Redis as SyncRedis
from redis.asyncio import Redis
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from tests import media_support as ms
from tests.analysis_support import Script, ScriptedDetector
from tests.auth_support import csrf_headers, login, patch_auth_resources, sign_up
from tests.conftest import (
    TEST_DATABASE_URL,
    TEST_REDIS_URL,
    assert_is_test_redis,
    make_settings,
    running_client,
)
from visioniq.main import create_app
from visioniq.ml.manager import ModelManager
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY, FAKE_SPEC
from visioniq.modules.analysis.queue import QueueUnavailableError
from visioniq.modules.analysis.runner import JobRunner
from visioniq.modules.model_catalog.status import ModelReport, WorkerReport, report_key

ANALYSES = "/api/v1/analyses"


@dataclass
class RecordingQueue:
    long_sent: list[uuid.UUID] = field(default_factory=list)
    sent: list[uuid.UUID] = field(default_factory=list)
    fail: bool = False
    delay_s: float = 0.0

    def send(self, job_id: uuid.UUID) -> None:
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise QueueUnavailableError("ConnectionError")
        self.sent.append(job_id)

    def send_long(self, job_id: uuid.UUID) -> None:
        self.long_sent.append(job_id)

    def close(self) -> None:
        return None


@dataclass
class Member:
    client: httpx.AsyncClient
    workspace_id: str
    media_id: str = ""


@dataclass
class AnalysisApp:
    app: FastAPI
    queue: RecordingQueue
    alice: Member
    bob: Member
    anonymous: httpx.AsyncClient

    def runner(self, script: Script | None = None) -> JobRunner:
        """A worker for this app's database and media root."""
        engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
        current = script or Script()
        return JobRunner(
            sessionmaker(engine, expire_on_commit=False, autoflush=False),
            self.app.state.media.storage,
            ModelManager(
                {FAKE_MODEL_KEY: FAKE_SPEC},
                lambda spec: ScriptedDetector(spec, current),
                max_loaded=1,
            ),
            deadline_s=60,
            max_image_bytes=20 * 1024 * 1024,
            max_image_pixels=40_000_000,
        )


Factory = Callable[..., AbstractAsyncContextManager[AnalysisApp]]


@pytest.fixture
def analysis_app_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
) -> Factory:
    patch_auth_resources(monkeypatch, redis_namespace)

    @asynccontextmanager
    async def factory(**overrides: object) -> AsyncIterator[AnalysisApp]:
        settings = {"email_backend": "memory", "analysis_fake_detector_enabled": True, **overrides}
        app = create_app(make_settings(tmp_path / "media", **settings))
        async with running_client(app) as anonymous:
            queue = RecordingQueue()
            app.state.analysis_queue = queue
            await sign_up(anonymous, "alice@example.com")
            await sign_up(anonymous, "bob@example.com")
            anonymous.cookies.clear()
            alice = await _member(app, "alice@example.com")
            bob = await _member(app, "bob@example.com")
            try:
                yield AnalysisApp(app, queue, alice, bob, anonymous)
            finally:
                await alice.client.aclose()
                await bob.client.aclose()

    return factory


@pytest.fixture
async def analysis_app(analysis_app_factory: Factory) -> AsyncIterator[AnalysisApp]:
    async with analysis_app_factory() as running:
        yield running


async def _member(app: FastAPI, email: str) -> Member:
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")
    response = await login(client, email)
    assert response.status_code == 200
    member = Member(client=client, workspace_id=response.json()["workspace"]["id"])
    uploaded = await client.post(
        "/api/v1/media",
        content=ms.png(size=(120, 80), image=ms.pattern((120, 80)).rotate(len(email))),
        headers={**csrf_headers(client), "Content-Type": "image/png"},
    )
    assert uploaded.status_code == 201
    member.media_id = uploaded.json()["id"]
    return member


async def submit(member: Member, **body: Any) -> httpx.Response:
    payload = {
        "media_id": member.media_id,
        "task": "detection",
        "model_key": FAKE_MODEL_KEY,
        **body,
    }
    return await member.client.post(ANALYSES, json=payload, headers=csrf_headers(member.client))


def error(response: httpx.Response) -> dict[str, Any]:
    body = dict(response.json()["error"])
    body.pop("request_id")
    return body


@contextmanager
def worker_report(models: dict[str, dict[str, Any]], role: str = "jobs") -> Iterator[str]:
    """Publish a bounded fixture report through the actual Redis status protocol."""
    assert_is_test_redis(TEST_REDIS_URL)
    name = "synthetic-" + uuid.uuid4().hex
    report = WorkerReport(
        version=1,
        worker_id=name,
        role=role,
        device="cpu",
        framework={"torch": "test"},
        started_at=time.time() - 60,
        reported_at=time.time(),
        models={k: ModelReport.model_validate(v) for k, v in models.items()},
    )
    with SyncRedis.from_url(TEST_REDIS_URL) as redis:
        redis.set(report_key(name), report.model_dump_json(), ex=15)
        try:
            yield name
        finally:
            redis.delete(report_key(name))
