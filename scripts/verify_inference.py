"""Validate the actual approved checkpoints in an isolated inference process."""

import math

from PIL import Image, ImageDraw, ImageFont

from visioniq.ml.analysis import infer, load
from visioniq.ml.catalogue import CLS, DET, available


def verify() -> None:
    for key in (DET, CLS):
        if not available(key):
            raise RuntimeError(f"Missing or invalid checkpoint for {key}")
    image = Image.new("RGB", (480, 360), "#a5b2bf")
    draw = ImageDraw.Draw(image)
    draw.ellipse((84, 36, 372, 324), fill="white", outline="black", width=10)
    draw.line([(164, 139), (228, 180), (299, 129)], fill="black", width=10)
    for live in (True, False):
        plain, _, _ = infer(image, DET, 0.5, live=live)
        print(
            "outline",
            "live" if live else "still",
            [(d["label"], round(d["score"], 4)) for d in plain["detections"]],
        )
    # Use a numbered dial for the same positive control as the browser.
    for number in range(1, 13):
        angle = number * math.pi / 6
        centre = (228 + 112 * math.sin(angle), 180 - 112 * math.cos(angle))
        draw.text(
            centre,
            str(number),
            font=ImageFont.load_default(size=24),
            anchor="mm",
            fill="#111111",
            stroke_width=1,
        )
    draw.ellipse((220, 172, 236, 188), fill="black")
    for live in (True, False):
        net = load(DET, live=live)[0]
        if net.rpn.post_nms_top_n() != (16 if live else 1000):
            raise AssertionError("Unexpected proposal count")
        result, _, _ = infer(image, DET, 0.5, live=live)
        clocks = [d for d in result["detections"] if d["label"] == "clock"]
        if not clocks or clocks[0]["score"] < 0.5:
            raise AssertionError("Clock missing")
        x1, y1, x2, y2 = clocks[0]["box"]
        if not (0 <= x1 < 228 < x2 <= 480 and 0 <= y1 < 180 < y2 <= 360):
            raise AssertionError("Box does not enclose the clock centre")
        print("live" if live else "still", "clock", round(clocks[0]["score"], 4))
    for key in (CLS, "resnet50-flip"):
        out, _, _ = infer(image, key, 0.5, k=5)
        scores = [p["score"] for p in out["predictions"]]
        if len(scores) != 5 or not 1 >= scores[0] >= scores[-1] >= 0:
            raise AssertionError("Invalid prediction scores")
        if sorted(scores, reverse=True) != scores:
            raise AssertionError("Predictions out of order")
        print(key, out["predictions"][0]["label"], round(scores[0], 4))


if __name__ == "__main__":
    verify()
