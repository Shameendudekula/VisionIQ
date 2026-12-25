import re
from uuid import uuid4

import pytest
from sqlalchemy import text

from tests.auth_support import csrf_headers, issue_token, login, register, sign_up, sql, verify
from tests.conftest import SAME_ORIGIN
from tests.dispatch_support import make_dispatcher
from tests.support.fake_smtp import FakeSmtpServer, Script
from tests.test_smtp_child import sender
from visioniq.ml.motion import ByteTracker
from visioniq.ml.types import Detection
from visioniq.modules.analysis.queue import QueueUnavailableError
from visioniq.worker.dispatch import dispatch


@pytest.mark.integration
async def test_verifier_alone_controls_credentials(auth_app):
    client = auth_app.client
    address = f"{uuid4()}@example.org"
    unauthorized = str(uuid4())
    resp = await client.post(
        "/api/v1/auth/register",
        json=dict(email=address, password=unauthorized),
        headers=SAME_ORIGIN,
    )
    assert resp.status_code == 422
    assert not sql("SELECT id FROM users")
    pending = await register(client, address)
    assert pending.status_code == 202 and not sql("SELECT id FROM users")
    owned = str(uuid4())
    assert (await verify(client, issue_token(address), password=owned)).status_code == 201
    assert (await register(client, address)).json() == pending.json()
    assert (await login(client, address, unauthorized)).status_code == 401
    assert (await login(client, address, owned)).status_code == 200


@pytest.mark.integration
@pytest.mark.parametrize("reset", [False, True])
async def test_mail_retries_real_smtp_after_421(auth_app, sessions, reset):
    client = auth_app.client
    address = f"{uuid4()}@example.org"
    if reset:
        await sign_up(client, address)
        assert (await login(client, address)).status_code == 200
        assert (
            await client.post(
                "/api/v1/auth/forgot", json={"email": address}, headers=csrf_headers(client)
            )
        ).status_code == 202
    else:
        assert (await register(client, address)).status_code == 202
    with FakeSmtpServer(Script(greeting="421 transient")) as smtp:
        dispatcher = make_dispatcher(sessions, sender(smtp.port))
        assert dispatcher.dispatch_once() == 1
        assert sql(
            "SELECT attempts,next_attempt_at>now() FROM email_outbox WHERE status='pending'"
        ) == [(1, True)]
        assert dispatcher.dispatch_once() == 0
        smtp.script.greeting = "220 recovered"
        sql("UPDATE email_outbox SET next_attempt_at=now() WHERE status='pending'")
        assert dispatcher.dispatch_once() == 1
        assert sql("SELECT attempts FROM email_outbox WHERE status='sent'") == [(2,)]
        assert len(smtp.observed.messages) == 1
        match = re.search(rb"/(reset|verify-email)#token=([\w-]+)", smtp.observed.messages[0])
        assert match and (match[1] == b"reset") == reset
        value = match[2].decode()
    new = str(uuid4())
    if reset:
        assert (
            await client.post(
                "/api/v1/auth/verify-email",
                json=dict(token=value, password=new, display_name="user"),
                headers=csrf_headers(client),
            )
        ).status_code == 400
        payload = dict(token=value, password=new)
        assert (
            await client.post("/api/v1/auth/reset", json=payload, headers=csrf_headers(client))
        ).status_code == 200
        assert (await client.get("/api/v1/auth/me")).status_code == 401
        assert (
            await client.post("/api/v1/auth/reset", json=payload, headers=csrf_headers(client))
        ).status_code == 400
    else:
        assert (
            await client.post(
                "/api/v1/auth/reset", json=dict(token=value, password=new), headers=SAME_ORIGIN
            )
        ).status_code == 400
        assert (await verify(client, value, password=new)).status_code == 201
    assert (await login(client, address, new)).status_code == 200


def test_outage_and_redelivery(world):
    jid = world.insert_job()

    class Queue:
        sent = []

        def send(self, key):
            self.sent.append(key)
            if len(self.sent) == 1:
                raise QueueUnavailableError()

    queue = Queue()
    with pytest.raises(QueueUnavailableError):
        dispatch(world.sessions, queue)
    assert world.job(jid).status == "queued"
    assert dispatch(world.sessions, queue) == 1
    assert queue.sent == [jid, jid]
    assert dispatch(world.sessions, queue) == 0
    with world.engine.begin() as conn:
        conn.execute(
            text("UPDATE analysis_jobs SET dispatched_at=now()-interval '61 seconds' WHERE id=:id"),
            dict(id=jid),
        )
    assert dispatch(world.sessions, queue) == 1
    from tests.analysis_support import make_runner

    runner = make_runner(world)
    assert runner.run(jid) == "succeeded"
    assert runner.run(jid) == "not_claimed"


def test_motion_occlusion_and_order():
    tracker = ByteTracker(frame_rate=4)

    def box(x):
        return Detection(1, "car", 0.95, x, 0, x + 40, 40)

    for i in range(10):
        boxes = [box(i * 5), box(115 - i * 5)]
        if i == 4:
            boxes.pop(0)
        if i % 2:
            boxes.reverse()
        rows = tracker.update(boxes)
        assert len(rows) == len(boxes)
        assert len(set(t.track_id for t in rows)) == len(rows)
        assert all(t.track_id == (1 if t.x1 == i * 5 else 2) for t in rows)


def test_tracking_low_confidence_and_class_separation():
    tracker = ByteTracker(frame_rate=4)

    def observation(label, score):
        return Detection(label, str(label), score, 10, 10, 40, 40)

    (first,) = tracker.update([observation(1, 0.88)])
    (weak,) = tracker.update([observation(1, 0.22)])
    assert weak.track_id == first.track_id
    assert tracker.update([observation(2, 0.9)]) == []
    rows = tracker.update([observation(2, 0.9), observation(1, 0.9)])
    assert len(rows) == 2
    assert all((t.class_id == 1) == (t.track_id == first.track_id) for t in rows)


def test_reference_calibration_and_heatmap():
    from fastapi import HTTPException
    from PIL import Image, ImageDraw

    from visioniq.ml.analysis import infer
    from visioniq.modules.analysis.jobs import calibration

    with pytest.raises(HTTPException):
        calibration([0.1] * 4)
    with pytest.raises(HTTPException):
        calibration([1.0] * 6)
    for method in ["global-contrast", "local-contrast"]:
        scores = [
            infer(Image.new("RGB", (100, 100), (i, i, i)), method, 0.5)[0]["score"]
            for i in range(0, 200, 20)
        ]
        threshold = calibration(scores)["threshold"]
        assert threshold == 0.01
        image = Image.new("RGB", (100, 100))
        ImageDraw.Draw(image).rectangle((35, 35, 65, 65), fill="white")
        result, heat, _ = infer(image, method, threshold)
        assert result["anomalous"] and result["fraction"] > 0
        assert result["exceedance_bounds"][0] <= 35
        assert any(low != high for low, high in heat.convert("RGB").getextrema())


def test_classical_pixel_mask_and_catalogue_policy():
    from PIL import Image, ImageDraw

    from visioniq.ml.analysis import infer
    from visioniq.ml.catalogue import CLS, DET, FILES, TASKS

    image = Image.new("RGB", (24, 24))
    ImageDraw.Draw(image).polygon([(0, 0), (0, 23), (23, 23)], fill="white")
    result, mask, _ = infer(image, "rgb-kmeans-4", 0.5)
    assert sum(r["pixels"] for r in result["regions"]) == 576
    assert mask.getpixel((1, 20)) != mask.getpixel((20, 1))
    assert mask.getpixel((20, 19)) == mask.getpixel((20, 1))
    assert set(FILES) == {CLS, DET}
    assert TASKS[CLS] == TASKS["resnet50-flip"]
