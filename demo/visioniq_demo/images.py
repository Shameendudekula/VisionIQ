"""Upload validation for anonymous visitors.

It follows the full application's upload path (``visioniq.modules.media.images``) and worker
decode (``visioniq.modules.analysis.runner``), with tighter limits for a shared, memory-bounded
host:

1. size limit on the raw bytes;
2. format from the magic bytes only (JPEG, PNG or WebP); the file name and declared type are
   ignored;
3. strict container parse by VisionIQ's own cleaners, which rebuild the file from an allow-list
   and drop all metadata except the orientation;
4. pixel limit from the parsed header, before any pixel is decoded;
5. full decode with Pillow restricted to the detected format's plugin, single frame only;
6. EXIF orientation applied, converted to RGB and, if needed, reduced so the longest side is at
   most :data:`MAX_EDGE`.

Everything happens in memory. Nothing is written to disk.
"""

import io
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from PIL import Image, ImageOps

# visioniq_demo/__init__.py has already put backend/src on sys.path.
from visioniq.modules.media.containers import (
    PNG_SIGNATURE,
    CleanedContainer,
    MalformedImageError,
    UnsupportedImageError,
    clean_jpeg,
    clean_png,
    clean_webp,
)

MAX_UPLOAD_MB: Final = 8
MAX_UPLOAD_BYTES: Final = MAX_UPLOAD_MB * 1024 * 1024
MAX_PIXELS: Final = 16_000_000
# The detector resizes its input to at most 1333 pixels on the long side, so a larger image only
# costs memory. 1600 leaves the detector's own resize in charge for typical photographs.
MAX_EDGE: Final = 1600

_CLEANERS: Final[dict[str, Callable[[bytes], CleanedContainer]]] = {
    "JPEG": clean_jpeg,
    "PNG": clean_png,
    "WEBP": clean_webp,
}
CORRUPT: Final = "The image is corrupt, incomplete or malformed."
UNSUPPORTED: Final = "The image uses a feature that is not supported (for example animation)."


class RejectedImageError(ValueError):
    """A visitor-safe message plus a short reason code. Neither repeats the file's content."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.message = message
        self.reason = reason


@dataclass(frozen=True, slots=True)
class DecodedImage:
    image: Image.Image  # upright RGB, longest side at most MAX_EDGE
    format: str  # "JPEG", "PNG" or "WEBP"
    original_size: tuple[int, int]  # upright size before any reduction
    decode_ms: float

    @property
    def reduced(self) -> bool:
        return self.image.size != self.original_size


def detect_format(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(PNG_SIGNATURE):
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def load_image(data: bytes) -> DecodedImage:
    start = time.perf_counter()
    if not data:
        raise RejectedImageError("The file is empty.", "empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise RejectedImageError(f"The image is larger than {MAX_UPLOAD_MB} MiB.", "too_large")
    image_format = detect_format(data)
    if image_format is None:
        raise RejectedImageError("Only JPEG, PNG and WebP images are accepted.", "unsupported_type")
    try:
        container = _CLEANERS[image_format](data)
    except UnsupportedImageError as exc:
        raise RejectedImageError(UNSUPPORTED, exc.reason) from None
    except MalformedImageError as exc:
        raise RejectedImageError(CORRUPT, exc.reason) from None
    if container.width * container.height > MAX_PIXELS:
        raise RejectedImageError(
            f"The image has more than {MAX_PIXELS // 1_000_000} million pixels.", "too_many_pixels"
        )
    try:
        with Image.open(io.BytesIO(container.data), formats=[image_format]) as raw:
            if raw.format != image_format or raw.size != (container.width, container.height):
                raise RejectedImageError(CORRUPT, "decoder_header_mismatch")
            # Second layer: the cleaners above already refuse PNG acTL, WebP ANIM/ANMF and drop
            # JPEG MPF, so this only matters if a future cleaner change lets a sequence through.
            if getattr(raw, "n_frames", 1) != 1:
                raise RejectedImageError(UNSUPPORTED, "decoder_multiple_frames")
            raw.load()
            upright = ImageOps.exif_transpose(raw) or raw
            rgb = upright.convert("RGB")
    except RejectedImageError:
        raise
    except Exception as exc:  # untrusted input: any decoder failure means the file is invalid
        raise RejectedImageError(CORRUPT, f"decoder_{type(exc).__name__}") from None
    original = rgb.size
    if max(original) > MAX_EDGE:
        rgb.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
    return DecodedImage(
        image=rgb,
        format=image_format,
        original_size=original,
        decode_ms=(time.perf_counter() - start) * 1000,
    )
