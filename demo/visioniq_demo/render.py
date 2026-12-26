"""Presentation of real model output: annotated images and summaries. No inference happens here."""

import io
from collections import Counter
from typing import Final

from PIL import Image, ImageDraw, ImageFont

from visioniq_demo.models import Detection

# The VisionIQ interface palette (frontend/src/app/globals.css), extended for more labels.
PALETTE: Final = (
    "#54e2b4",
    "#8eb8ff",
    "#f4c77c",
    "#ff8c91",
    "#b678fa",
    "#19bde6",
    "#e9ac28",
    "#fb7292",
)


def colour_for(label: str, labels: list[str]) -> str:
    """Stable per-result colours: labels in order of first appearance."""
    return PALETTE[labels.index(label) % len(PALETTE)]


def _hex_rgb(value: str) -> tuple[int, int, int]:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def annotate(image: Image.Image, detections: tuple[Detection, ...]) -> Image.Image:
    """Boxes and label chips scaled to the image, drawn on a copy."""
    out = image.convert("RGB").copy()
    if not detections:
        return out
    labels = list(dict.fromkeys(d.label for d in detections))
    scale = max(out.size) / 1000
    width = max(2, round(3 * scale))
    font = ImageFont.load_default(size=max(12, round(17 * scale)))
    draw = ImageDraw.Draw(out, "RGBA")
    # Lowest score first, so the most confident boxes and labels end up on top.
    for det in sorted(detections, key=lambda d: d.score):
        r, g, b = _hex_rgb(colour_for(det.label, labels))
        x1, y1, x2, y2 = det.box
        draw.rectangle((x1, y1, x2, y2), outline=(r, g, b, 255), width=width)
        text = f"{det.label} {det.score:.0%}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        pad = max(3, round(4 * scale))
        chip_h = bottom - top + 2 * pad
        chip_y = y1 - chip_h if y1 - chip_h >= 0 else y1
        chip = (x1, chip_y, x1 + right - left + 2 * pad, chip_y + chip_h)
        draw.rectangle(chip, fill=(r, g, b, 235))
        draw.text((x1 + pad - left, chip_y + pad - top), text, font=font, fill=(9, 14, 19, 255))
    return out


def png_bytes(image: Image.Image) -> bytes:
    """A metadata-free PNG of the annotated result, built in memory."""
    buffer = io.BytesIO()
    # Level 3 is about 20x faster than optimize=True for a 1.5-megapixel result, at a similar size.
    image.save(buffer, format="PNG", compress_level=3)
    return buffer.getvalue()


def jpeg_bytes(image: Image.Image, quality: int = 85) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def counts(detections: tuple[Detection, ...]) -> list[tuple[str, int]]:
    """Objects per label, most frequent first, ties alphabetical."""
    tally = Counter(d.label for d in detections)
    return sorted(tally.items(), key=lambda item: (-item[1], item[0]))
