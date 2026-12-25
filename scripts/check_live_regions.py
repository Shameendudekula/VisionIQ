"""Evaluate one large generated drawing at a time through the isolated QA frame queue."""

import io
import json
import random
import time
import uuid

import numpy as np
from generate_live_items import LABELS, object_art
from PIL import Image, ImageDraw
from redis import Redis
from visioniq.core.config import get_worker_settings
from visioniq.ml.generated_items import overlap
from visioniq.worker.app import celery_app


def send(client, data, mode):
    token = uuid.uuid4().hex
    if not client.set("frame:" + token, data, ex=10, nx=True):
        raise RuntimeError("Frame collision")
    start = time.monotonic()
    celery_app.send_task(
        "visioniq.frame",
        args=[token, 0.75 if mode == "detect" else 0, mode],
        queue="live",
        retry=False,
        expires=10,
    )
    while time.monotonic() - start < 38:
        result = client.getdel("result:" + token)
        if result:
            return json.loads(result)["detections"]
        time.sleep(0.015)
    raise RuntimeError("QA worker timed out")


def main():
    rng = random.Random("viq-single-object-20261222")
    results = []
    with Redis.from_url(
        str(get_worker_settings().redis_url), socket_timeout=2
    ) as client:
        for label in [*LABELS, *([None] * 16)]:
            image = Image.new(
                "RGB", (480, 360), rng.choice(["#b1aa9c", "#677b88", "#a39284"])
            )
            draw = ImageDraw.Draw(image, "RGBA")
            for _ in range(10):
                x, y = rng.randint(0, 480), rng.randint(0, 360)
                draw.rectangle((x, y, x + 114, y + 132), fill=(34, 55, 88, 25))
            truth = None
            if label:
                obj = object_art(label, rng, 3).rotate(
                    rng.uniform(-30, 30), Image.Resampling.BICUBIC, expand=True
                )
                obj = obj.crop(obj.getbbox())
                scale = rng.randint(210, 308) / max(obj.size)
                w, h = [round(n * scale) for n in obj.size]
                obj = obj.resize((w, h), Image.Resampling.LANCZOS)
                x, y = (480 - w) // 2, (360 - h) // 2
                image.paste(obj, (x, y), obj)
                truth = [x, y, x + w, y + h]
            for quality in (82, 88):
                buf = io.BytesIO()
                image.save(buf, "JPEG", quality=quality)
                image = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
            row = {"label": label, "truth": truth}
            for mode in ("detect", "trained"):
                detections = send(client, buf.getvalue(), mode)
                correct = any(
                    d["label"] == label
                    and overlap(np.array(d["box"]), np.array([truth]))[0] >= 0.5
                    for d in detections
                )
                row[mode] = {
                    "correct": correct,
                    "false_positives": len(detections) - int(correct),
                    "detections": detections,
                }
            results.append(row)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
