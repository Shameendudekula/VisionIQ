"""Profile proposal budgets using a generated clock with a known COCO label."""

import statistics
import time

from PIL import Image, ImageDraw

from visioniq.ml.analysis import infer, load
from visioniq.ml.catalogue import DET

image = Image.new("RGB", (480, 360), "#a5b2bf")
draw = ImageDraw.Draw(image)
draw.ellipse((84, 36, 372, 324), fill="white", outline="black", width=10)
draw.line([(164, 139), (228, 180), (299, 129)], fill="black", width=10)
net, _, _ = load(DET, live=False)
net.transform.min_size = (192,)
net.transform.max_size = 320
for budget in (1000, 128, 64, 32, 16, 8):
    net.rpn._post_nms_top_n["testing"] = budget
    infer(image, DET, 0.5)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        result, _, stats = infer(image, DET, 0.5)
        times.append(round((time.perf_counter() - start) * 1000, 2))
    print(
        budget,
        times,
        statistics.median(times),
        [(d["label"], round(d["score"], 4)) for d in result["detections"][:3]],
        flush=True,
    )
