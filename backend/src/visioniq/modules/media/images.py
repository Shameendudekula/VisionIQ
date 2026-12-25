"""Upload validation and cleaning (ADR-0013, point 2; ADR-0012, point 6).

:func:`prepare_image` runs, in order, without trusting the file name or the client's type:

1. **Signature:** the format comes from the magic bytes; it must be JPEG, PNG or WebP and match
   the declared ``Content-Type``.
2. **Container:** a strict parse that rebuilds the file from an allow-list
   (:mod:`.containers`): metadata removed, image data copied byte for byte.
3. **Pixel limit**, from the header, **before anything is decoded**.
4. **Full decode** of the cleaned file with Pillow, restricted to the detected format's plugin
   only, so no other decoder (TIFF, JPEG 2000, AVIF...) ever sees the bytes. The size Pillow reads
   must equal the parsed one; any decoder error rejects the upload.

It is blocking and CPU-bound: the API runs it in the media executor, never on the event loop.
"""

import hashlib
import io
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from PIL import Image

from visioniq.modules.media.containers import (
    PNG_SIGNATURE,
    Cleaner,
    MalformedImageError,
    UnsupportedImageError,
    clean_jpeg,
    clean_png,
    clean_webp,
)
from visioniq.modules.media.errors import (
    ImageInvalidError,
    MediaTypeMismatchError,
    TooManyPixelsError,
    UnsupportedMediaTypeError,
)
from visioniq.modules.media.exif import displayed_size


class ImageFormat(StrEnum):
    """An accepted format; the value is its media type."""

    JPEG = "image/jpeg"
    PNG = "image/png"
    WEBP = "image/webp"

    @property
    def extension(self) -> str:
        return _EXTENSIONS[self]

    @property
    def pillow_format(self) -> str:
        return _PILLOW_FORMATS[self]


_EXTENSIONS: Final = {ImageFormat.JPEG: "jpg", ImageFormat.PNG: "png", ImageFormat.WEBP: "webp"}
_PILLOW_FORMATS: Final = {
    ImageFormat.JPEG: "JPEG",
    ImageFormat.PNG: "PNG",
    ImageFormat.WEBP: "WEBP",
}
_CLEANERS: Final[dict[ImageFormat, Cleaner]] = {
    ImageFormat.JPEG: clean_jpeg,
    ImageFormat.PNG: clean_png,
    ImageFormat.WEBP: clean_webp,
}
UNSUPPORTED_FEATURE_MESSAGE: Final = (
    "The image uses a feature that is not supported (for example animation)."
)


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """A validated, cleaned image, ready to store."""

    format: ImageFormat
    data: bytes  # the cleaned file: this is what is stored
    width: int  # as displayed, with the orientation applied
    height: int
    orientation: int | None  # 1-8; None when absent or unreadable (shown as stored)
    metadata_problem: str | None  # reason code when the EXIF block was unreadable and dropped
    sha256: bytes  # of ``data``

    @property
    def size_bytes(self) -> int:
        return len(self.data)


def parse_declared_type(value: str | None) -> ImageFormat | None:
    """The format a ``Content-Type`` header names (parameters ignored), if it is accepted."""
    if value is None:
        return None
    media_type = value.split(";", 1)[0].strip().lower()
    try:
        return ImageFormat(media_type)
    except ValueError:
        return None


def detect_format(data: bytes) -> ImageFormat | None:
    if data.startswith(b"\xff\xd8\xff"):
        return ImageFormat.JPEG
    if data.startswith(PNG_SIGNATURE):
        return ImageFormat.PNG
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ImageFormat.WEBP
    return None


def prepare_image(data: bytes, declared: ImageFormat, *, max_pixels: int) -> PreparedImage:
    detected = detect_format(data)
    if detected is None:
        raise UnsupportedMediaTypeError
    if detected is not declared:
        raise MediaTypeMismatchError
    try:
        container = _CLEANERS[detected](data)
    except UnsupportedImageError as exc:
        raise ImageInvalidError(exc.reason, UNSUPPORTED_FEATURE_MESSAGE) from None
    except MalformedImageError as exc:
        raise ImageInvalidError(exc.reason) from None
    if container.width * container.height > max_pixels:
        raise TooManyPixelsError(max_pixels)
    _decode(container.data, detected, (container.width, container.height))
    orientation = container.orientation
    width, height = displayed_size(container.width, container.height, orientation.value)
    return PreparedImage(
        format=detected,
        data=container.data,
        width=width,
        height=height,
        orientation=orientation.value,
        metadata_problem=orientation.problem,
        sha256=hashlib.sha256(container.data).digest(),
    )


def _decode(data: bytes, image_format: ImageFormat, size: tuple[int, int]) -> None:
    """Decode every pixel. The size was checked against the limit before this is called."""
    try:
        with Image.open(io.BytesIO(data), formats=[image_format.pillow_format]) as image:
            if image.format != image_format.pillow_format or image.size != size:
                raise ImageInvalidError("decoder_header_mismatch")
            if getattr(image, "n_frames", 1) != 1:
                raise ImageInvalidError("decoder_multiple_frames", UNSUPPORTED_FEATURE_MESSAGE)
            image.load()
    except ImageInvalidError:
        raise
    except Exception as exc:  # untrusted input: any decoder failure means the file is invalid
        raise ImageInvalidError(f"decoder_{type(exc).__name__}") from None
